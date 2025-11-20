# PowerShell script to push Crypto GRU Trading Agent to GitHub
# Run with: powershell -ExecutionPolicy Bypass -File push_to_github.ps1

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Pushing Crypto GRU Trading Agent to GitHub" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Check if Git is installed
Write-Host "[1/7] Checking Git installation..." -ForegroundColor Yellow
$gitInstalled = $false

# Try to find Git in common locations
$gitPaths = @(
    "git",
    "C:\Program Files\Git\cmd\git.exe",
    "C:\Program Files (x86)\Git\cmd\git.exe",
    "$env:LOCALAPPDATA\Programs\Git\cmd\git.exe"
)

$gitExe = $null
foreach ($path in $gitPaths) {
    try {
        if ($path -eq "git") {
            $result = Get-Command git -ErrorAction SilentlyContinue
            if ($result) {
                $gitExe = "git"
                $gitInstalled = $true
                break
            }
        } else {
            if (Test-Path $path) {
                $gitExe = $path
                $gitInstalled = $true
                break
            }
        }
    } catch {
        continue
    }
}

if (-not $gitInstalled) {
    Write-Host "ERROR: Git is not installed or not in PATH!" -ForegroundColor Red
    Write-Host ""
    Write-Host "Please install Git from one of these options:" -ForegroundColor Yellow
    Write-Host "1. Download from: https://git-scm.com/download/win" -ForegroundColor White
    Write-Host "2. Install via winget: winget install --id Git.Git -e --source winget" -ForegroundColor White
    Write-Host "3. Install via Chocolatey: choco install git" -ForegroundColor White
    Write-Host ""
    Write-Host "After installation, restart PowerShell and run this script again." -ForegroundColor Yellow
    Write-Host ""
    
    $install = Read-Host "Would you like to open the Git download page? (Y/N)"
    if ($install -eq "Y" -or $install -eq "y") {
        Start-Process "https://git-scm.com/download/win"
    }
    
    exit 1
}

Write-Host "OK: Git is installed" -ForegroundColor Green
if ($gitExe -ne "git") {
    Write-Host "   Found at: $gitExe" -ForegroundColor Gray
}
Write-Host ""

# Navigate to script directory
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptDir

Write-Host "[2/7] Initializing Git repository..." -ForegroundColor Yellow
if (-not (Test-Path ".git")) {
    if ($gitExe -eq "git") {
        & git init
    } else {
        & $gitExe init
    }
    Write-Host "OK: Repository initialized" -ForegroundColor Green
} else {
    Write-Host "OK: Repository already exists" -ForegroundColor Green
}
Write-Host ""

Write-Host "[3/7] Adding all files..." -ForegroundColor Yellow
if ($gitExe -eq "git") {
    & git add .
} else {
    & $gitExe add .
}
Write-Host "OK: Files added" -ForegroundColor Green
Write-Host ""

Write-Host "[4/7] Creating commit..." -ForegroundColor Yellow
$commitMessage = "Initial commit: Crypto GRU Trading Agent with CrewAI, Mem0, and TOON format"
if ($gitExe -eq "git") {
    & git commit -m $commitMessage 2>&1 | Out-Null
} else {
    & $gitExe commit -m $commitMessage 2>&1 | Out-Null
}
if ($LASTEXITCODE -eq 0) {
    Write-Host "OK: Commit created" -ForegroundColor Green
} else {
    Write-Host "WARNING: No changes to commit or commit already exists" -ForegroundColor Yellow
}
Write-Host ""

Write-Host "[5/7] Configuring remote repository..." -ForegroundColor Yellow
if ($gitExe -eq "git") {
    & git remote remove origin 2>&1 | Out-Null
    & git remote add origin https://github.com/kp27302/Test-Xore.git
} else {
    & $gitExe remote remove origin 2>&1 | Out-Null
    & $gitExe remote add origin https://github.com/kp27302/Test-Xore.git
}
Write-Host "OK: Remote repository configured" -ForegroundColor Green
Write-Host ""

Write-Host "[6/7] Setting main branch..." -ForegroundColor Yellow
if ($gitExe -eq "git") {
    & git branch -M main 2>&1 | Out-Null
} else {
    & $gitExe branch -M main 2>&1 | Out-Null
}
Write-Host "OK: Branch set to main" -ForegroundColor Green
Write-Host ""

Write-Host "[7/7] Pushing to GitHub..." -ForegroundColor Yellow
Write-Host "NOTE: You may be prompted for GitHub credentials" -ForegroundColor Cyan
Write-Host "      Use your username and a Personal Access Token" -ForegroundColor Cyan
Write-Host "      Create token at: https://github.com/settings/tokens" -ForegroundColor Cyan
Write-Host ""

if ($gitExe -eq "git") {
    & git push -u origin main
} else {
    & $gitExe push -u origin main
}

if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "========================================" -ForegroundColor Green
    Write-Host "SUCCESS! Code pushed to GitHub" -ForegroundColor Green
    Write-Host "========================================" -ForegroundColor Green
    Write-Host "Repository: https://github.com/kp27302/Test-Xore" -ForegroundColor Cyan
    Write-Host ""
} else {
    Write-Host ""
    Write-Host "ERROR: Push failed!" -ForegroundColor Red
    Write-Host ""
    Write-Host "Possible issues:" -ForegroundColor Yellow
    Write-Host "- Repository doesn't exist on GitHub (create it first at https://github.com/new)" -ForegroundColor White
    Write-Host "- Authentication failed (use Personal Access Token, not password)" -ForegroundColor White
    Write-Host "- Network connection issue" -ForegroundColor White
    Write-Host ""
    Write-Host "Create Personal Access Token at:" -ForegroundColor Yellow
    Write-Host "https://github.com/settings/tokens" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "Make sure to:" -ForegroundColor Yellow
    Write-Host "1. Create repository 'Test-Xore' on GitHub first" -ForegroundColor White
    Write-Host "2. Generate a token with 'repo' scope" -ForegroundColor White
    Write-Host "3. Use the token as your password when prompted" -ForegroundColor White
    Write-Host ""
}

Write-Host "Press any key to exit..."
$null = $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")

