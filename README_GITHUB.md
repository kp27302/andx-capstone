# Quick Start: Push to GitHub

## If Git is NOT Installed

### Option 1: Use PowerShell Script (Recommended)
```powershell
powershell -ExecutionPolicy Bypass -File install_git.ps1
```

This script will:
- Check if Git is already installed
- Offer to install via winget (if available)
- Offer to install via Chocolatey (if available)
- Open download page for manual installation

### Option 2: Install Git Manually
1. Download from: https://git-scm.com/download/win
2. Run the installer
3. **Restart PowerShell** after installation
4. Run: `powershell -ExecutionPolicy Bypass -File push_to_github.ps1`

### Option 3: Use Windows Package Manager
```powershell
winget install --id Git.Git -e --source winget
```

## If Git IS Installed

### Quick Push (PowerShell)
```powershell
powershell -ExecutionPolicy Bypass -File push_to_github.ps1
```

### Quick Push (Batch)
Double-click `push_to_github.bat`

### Manual Commands
```powershell
cd "C:\Users\msk23006work\Downloads\ML Agent\crypto-gru-agent"
git init
git add .
git commit -m "Initial commit: Crypto GRU Trading Agent"
git remote add origin https://github.com/kp27302/Test-Xore.git
git branch -M main
git push -u origin main
```

## Before Pushing

1. **Create the repository on GitHub**:
   - Go to: https://github.com/new
   - Repository name: `Test-Xore`
   - Make it public or private
   - **Do NOT** initialize with README

2. **Create a Personal Access Token**:
   - Go to: https://github.com/settings/tokens
   - Click "Generate new token (classic)"
   - Select scope: `repo` (full control)
   - Copy the token (you'll need it when pushing)

3. **When prompted for credentials**:
   - Username: `kp27302`
   - Password: **Use your Personal Access Token** (not your GitHub password)

## Troubleshooting

**"git is not recognized"**
- Git is not installed or not in PATH
- Run: `install_git.ps1` or install manually
- Restart PowerShell after installation

**"Repository not found"**
- Create the repository on GitHub first
- Make sure the name is exactly: `Test-Xore`

**"Authentication failed"**
- Use Personal Access Token, not password
- Make sure token has `repo` scope

**"Remote origin already exists"**
```powershell
git remote remove origin
git remote add origin https://github.com/kp27302/Test-Xore.git
```

