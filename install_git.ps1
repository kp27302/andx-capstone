# PowerShell script to help install Git on Windows
# Run with: powershell -ExecutionPolicy Bypass -File install_git.ps1

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Git Installation Helper" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Check if Git is already installed
Write-Host "Checking if Git is already installed..." -ForegroundColor Yellow
try {
    $gitVersion = git --version 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "OK: Git is already installed!" -ForegroundColor Green
        Write-Host "Version: $gitVersion" -ForegroundColor Gray
        Write-Host ""
        Write-Host "You can now run: push_to_github.ps1" -ForegroundColor Cyan
        exit 0
    }
} catch {
    Write-Host "Git is not installed" -ForegroundColor Red
}

Write-Host ""
Write-Host "Git Installation Options:" -ForegroundColor Yellow
Write-Host ""

# Option 1: Check for winget
Write-Host "[1] Install via winget (Windows Package Manager)" -ForegroundColor Cyan
try {
    $wingetVersion = winget --version 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "   ✓ winget is available" -ForegroundColor Green
        Write-Host "   Run: winget install --id Git.Git -e --source winget" -ForegroundColor White
        $useWinget = Read-Host "   Install Git using winget now? (Y/N)"
        if ($useWinget -eq "Y" -or $useWinget -eq "y") {
            Write-Host "   Installing Git via winget..." -ForegroundColor Yellow
            winget install --id Git.Git -e --source winget
            Write-Host "   Please restart PowerShell after installation" -ForegroundColor Yellow
            exit 0
        }
    } else {
        Write-Host "   ✗ winget is not available" -ForegroundColor Gray
    }
} catch {
    Write-Host "   ✗ winget is not available" -ForegroundColor Gray
}

Write-Host ""

# Option 2: Check for Chocolatey
Write-Host "[2] Install via Chocolatey" -ForegroundColor Cyan
try {
    $chocoVersion = choco --version 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "   ✓ Chocolatey is available" -ForegroundColor Green
        Write-Host "   Run: choco install git -y" -ForegroundColor White
        $useChoco = Read-Host "   Install Git using Chocolatey now? (Y/N)"
        if ($useChoco -eq "Y" -or $useChoco -eq "y") {
            Write-Host "   Installing Git via Chocolatey..." -ForegroundColor Yellow
            choco install git -y
            Write-Host "   Please restart PowerShell after installation" -ForegroundColor Yellow
            exit 0
        }
    } else {
        Write-Host "   ✗ Chocolatey is not available" -ForegroundColor Gray
    }
} catch {
    Write-Host "   ✗ Chocolatey is not available" -ForegroundColor Gray
}

Write-Host ""

# Option 3: Manual download
Write-Host "[3] Manual Download" -ForegroundColor Cyan
Write-Host "   Download Git from: https://git-scm.com/download/win" -ForegroundColor White
Write-Host "   After installation, restart PowerShell" -ForegroundColor White
$openDownload = Read-Host "   Open download page now? (Y/N)"
if ($openDownload -eq "Y" -or $openDownload -eq "y") {
    Start-Process "https://git-scm.com/download/win"
}

Write-Host ""
Write-Host "After installing Git, restart PowerShell and run:" -ForegroundColor Yellow
Write-Host "  powershell -ExecutionPolicy Bypass -File push_to_github.ps1" -ForegroundColor Cyan
Write-Host ""

