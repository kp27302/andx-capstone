@echo off
echo ========================================
echo Pushing Crypto GRU Trading Agent to GitHub
echo ========================================
echo.

cd /d "%~dp0"

echo [1/6] Checking Git installation...
git --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Git is not installed!
    echo.
    echo Please install Git using one of these methods:
    echo   1. Download from: https://git-scm.com/download/win
    echo   2. Run: powershell -ExecutionPolicy Bypass -File install_git.ps1
    echo   3. Use winget: winget install --id Git.Git -e --source winget
    echo.
    pause
    exit /b 1
)
echo OK: Git is installed
echo.

echo [2/6] Initializing Git repository...
if not exist ".git" (
    git init
    echo OK: Repository initialized
) else (
    echo OK: Repository already exists
)
echo.

echo [3/6] Adding all files...
git add .
echo OK: Files added
echo.

echo [4/6] Creating commit...
git commit -m "Initial commit: Crypto GRU Trading Agent with CrewAI, Mem0, and TOON format" 2>nul
if errorlevel 1 (
    echo WARNING: No changes to commit or commit already exists
) else (
    echo OK: Commit created
)
echo.

echo [5/6] Configuring remote repository...
git remote remove origin 2>nul
git remote add origin https://github.com/kp27302/Test-Xore.git
echo OK: Remote repository configured
echo.

echo [6/6] Pushing to GitHub...
echo NOTE: You may be prompted for GitHub credentials
echo       Use your username and a Personal Access Token
echo.
git branch -M main 2>nul
git push -u origin main

if errorlevel 1 (
    echo.
    echo ERROR: Push failed!
    echo.
    echo Possible issues:
    echo - Repository doesn't exist on GitHub (create it first)
    echo - Authentication failed (use Personal Access Token)
    echo - Network connection issue
    echo.
    echo Create Personal Access Token at:
    echo https://github.com/settings/tokens
    echo.
) else (
    echo.
    echo ========================================
    echo SUCCESS! Code pushed to GitHub
    echo ========================================
    echo Repository: https://github.com/kp27302/Test-Xore
    echo.
)

pause

