# Push Code to GitHub - Instructions

## Prerequisites

1. **Install Git** (if not already installed):
   - Download from: https://git-scm.com/download/win
   - Run the installer
   - Restart your terminal/command prompt after installation

2. **Verify Git Installation**:
   ```bash
   git --version
   ```

## Push to GitHub

Once Git is installed, run these commands from the project root (`crypto-gru-agent`):

### Step 1: Initialize Git Repository (if not already done)
```bash
cd "C:\Users\msk23006work\Downloads\ML Agent\crypto-gru-agent"
git init
```

### Step 2: Add All Files
```bash
git add .
```

### Step 3: Create Initial Commit
```bash
git commit -m "Initial commit: Crypto GRU Trading Agent with CrewAI, Mem0, and TOON format"
```

### Step 4: Add Remote Repository
```bash
git remote add origin https://github.com/kp27302/Test-Xore.git
```

### Step 5: Set Main Branch
```bash
git branch -M main
```

### Step 6: Push to GitHub
```bash
git push -u origin main
```

**Note**: You may be prompted for GitHub credentials. Use:
- Username: `kp27302`
- Password: Use a Personal Access Token (not your GitHub password)
  - Create one at: https://github.com/settings/tokens
  - Select scopes: `repo` (full control of private repositories)

## Alternative: Using GitHub Desktop

If you prefer a GUI:

1. **Install GitHub Desktop**: https://desktop.github.com/
2. **Open GitHub Desktop**
3. **File → Add Local Repository**
4. **Select**: `C:\Users\msk23006work\Downloads\ML Agent\crypto-gru-agent`
5. **Publish Repository** → Select `kp27302/Test-Xore`

## Quick Script

Save this as `push_to_github.bat` in the project root:

```batch
@echo off
cd /d "%~dp0"
echo Initializing Git repository...
git init
echo Adding all files...
git add .
echo Creating commit...
git commit -m "Initial commit: Crypto GRU Trading Agent with CrewAI, Mem0, and TOON format"
echo Adding remote repository...
git remote add origin https://github.com/kp27302/Test-Xore.git
echo Setting main branch...
git branch -M main
echo Pushing to GitHub...
git push -u origin main
echo Done!
pause
```

Then double-click `push_to_github.bat` to run it.

## Troubleshooting

**Issue: "Repository not found"**
- Make sure the repository `kp27302/Test-Xore` exists on GitHub
- Create it at: https://github.com/new if it doesn't exist

**Issue: Authentication failed**
- Use a Personal Access Token instead of password
- Create token: https://github.com/settings/tokens

**Issue: "Remote origin already exists"**
- Remove existing remote: `git remote remove origin`
- Then add again: `git remote add origin https://github.com/kp27302/Test-Xore.git`

