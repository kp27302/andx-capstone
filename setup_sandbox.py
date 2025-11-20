"""Setup script for Crypto GRU Trading Agent sandbox environment"""
import subprocess
import shutil
import sys
from pathlib import Path
from typing import List, Optional

# Import skills config from the app
sys.path.insert(0, str(Path(__file__).parent / "backend"))
from app.config.skills_config import download_scientific_skills


def setup_uv_environment(
    backend_path: Path,
    trading_packages: Optional[List[str]] = None
) -> None:
    """
    Create a uv virtual environment and install trading agent packages.
    
    Args:
        backend_path: Path to the backend directory
        trading_packages: List of packages to install. If None, installs default trading packages.
    """
    if trading_packages is None:
        trading_packages = [
            "fastapi>=0.104.0",
            "uvicorn[standard]>=0.24.0",
            "crewai>=0.28.0",
            "mem0ai>=1.0.0",
            "torch>=2.0.0",
            "xgboost>=2.0.0",
            "transformers>=4.30.0",
            "numpy>=1.24.0",
            "pandas>=2.0.0",
            "scikit-learn>=1.3.0",
            "scipy>=1.10.0",
            "requests>=2.31.0",
            "beautifulsoup4>=4.12.0",
            "feedparser>=6.0.0",
            "python-dotenv>=1.0.0",
            "ta>=0.10.0",
            "openai>=1.0.0",
            "langchain-openai>=0.1.0",
            "redis>=5.0.0",
            "psycopg2-binary>=2.9.0",
            "pydantic>=2.0.0",
            "websockets>=12.0",
            "celery>=5.3.0",
            "psutil>=5.9.0",
        ]
    
    print("\nCreating uv virtual environment...")
    venv_path = backend_path / ".venv"
    
    try:
        # Create uv environment
        subprocess.run(
            ["uv", "venv", str(venv_path)],
            check=True,
            capture_output=True,
            text=True
        )
        print(f"  [+] Virtual environment created at {venv_path}")
        
        # Install trading agent packages
        print("\nInstalling trading agent packages...")
        
        # Determine Python executable path based on OS
        import sys
        if sys.platform == "win32":
            python_exe = venv_path / "Scripts" / "python.exe"
        else:
            python_exe = venv_path / "bin" / "python"
        
        # Use uv pip to install packages
        install_cmd = ["uv", "pip", "install", "--python", str(python_exe)] + trading_packages
        
        print(f"  Installing {len(trading_packages)} packages...")
        print("  (This may take a few minutes...)")
        
        result = subprocess.run(
            install_cmd,
            check=True,
            capture_output=True,
            text=True
        )
        
        print("  [+] All packages installed successfully")
        
        print(f"\nVirtual environment ready at {venv_path.absolute()}")
        print(f"  To activate: source {venv_path}/bin/activate  (Linux/Mac)")
        print(f"  To activate: {venv_path}\\Scripts\\activate  (Windows)")
        
    except subprocess.CalledProcessError as e:
        print(f"Error setting up uv environment: {e.stderr}")
        print("Make sure uv is installed: https://github.com/astral-sh/uv")
        raise
    except FileNotFoundError:
        print("Error: 'uv' command not found")
        print("Please install uv: https://github.com/astral-sh/uv")
        print("  curl -LsSf https://astral.sh/uv/install.sh | sh")
        print("  Or on Windows: powershell -ExecutionPolicy ByPass -c \"irm https://astral.sh/uv/install.ps1 | iex\"")
        raise


def copy_env_file() -> None:
    """
    Copy the .env.example file to .env if .env doesn't exist.
    """
    env_example = Path("backend/.env.example")
    env_file = Path("backend/.env")
    
    if not env_example.exists():
        print("\nWarning: .env.example file not found")
        print(f"  Looked for: {env_example.absolute()}")
        return
    
    if env_file.exists():
        print(f"\n[!] .env file already exists at {env_file.absolute()}")
        print("  Skipping copy. Edit it manually if needed.")
        return
    
    try:
        # Create backend directory if it doesn't exist
        env_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Copy the .env.example file to .env
        shutil.copy2(env_example, env_file)
        print(f"\n[+] Copied .env.example to {env_file.absolute()}")
        print("  ⚠️  Please edit .env and add your API keys!")
        
    except Exception as e:
        print(f"Error copying .env file: {e}")
        raise


def setup_data_directories() -> None:
    """Create necessary data directories"""
    data_dirs = [
        "backend/data/raw/market/2025",
        "backend/data/raw/onchain/2025",
        "backend/data/raw/news/2025",
        "backend/data/processed/features",
        "backend/data/processed/sequences",
        "backend/data/processed/indicators",
        "backend/data/models/gru",
        "backend/data/models/xgboost",
        "backend/data/models/metadata",
        "backend/data/trades",
        "backend/data/memory/chroma",
        "backend/logs",
    ]
    
    print("\nCreating data directories...")
    for dir_path in data_dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"  [+] {dir_path}")


def setup_frontend() -> None:
    """Setup frontend dependencies"""
    frontend_path = Path("frontend")
    
    if not frontend_path.exists():
        print("\n[!] Frontend directory not found, skipping frontend setup")
        return
    
    print("\nSetting up frontend...")
    
    # Check if node_modules exists
    if (frontend_path / "node_modules").exists():
        print("  [!] node_modules already exists, skipping npm install")
        return
    
    try:
        print("  Installing frontend dependencies...")
        subprocess.run(
            ["npm", "install"],
            cwd=frontend_path,
            check=True,
            capture_output=True,
            text=True
        )
        print("  [+] Frontend dependencies installed")
    except subprocess.CalledProcessError as e:
        print(f"  [!] Error installing frontend dependencies: {e.stderr}")
        print("  Make sure Node.js is installed: https://nodejs.org/")
    except FileNotFoundError:
        print("  [!] npm not found. Please install Node.js: https://nodejs.org/")


def setup_sandbox() -> None:
    """
    Setup the sandbox directory with scientific skills and uv environment.
    """
    backend_path = Path("backend")
    backend_path.mkdir(exist_ok=True)
    
    print("=" * 60)
    print("Crypto GRU Trading Agent - Sandbox Setup")
    print("=" * 60)
    
    # Setup data directories
    setup_data_directories()
    
    # Copy .env file from example
    copy_env_file()
    
    # Download scientific skills (optional)
    try:
        print("\nSetting up scientific skills (optional)...")
        download_scientific_skills(
            target_dir="backend/sandbox/.claude/skills",
            github_repo="K-Dense-AI/claude-scientific-skills",
            source_path="scientific-skills",
            branch="main"
        )
    except Exception as e:
        print(f"  [!] Could not download scientific skills: {e}")
        print("  Continuing without scientific skills...")
    
    # Create uv virtual environment and install trading packages
    try:
        setup_uv_environment(backend_path)
    except Exception as e:
        print(f"\n[!] Error setting up uv environment: {e}")
        print("  You can still use pip: cd backend && pip install -r requirements.txt")
    
    # Setup frontend
    setup_frontend()
    
    print("\n" + "=" * 60)
    print("Sandbox setup complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Edit backend/.env and add your API keys")
    print("2. Activate virtual environment:")
    print("   - Linux/Mac: source backend/.venv/bin/activate")
    print("   - Windows: backend\\.venv\\Scripts\\activate")
    print("3. Start Redis: redis-server")
    print("4. Start backend: cd backend && uvicorn main:app --reload")
    print("5. Start frontend: cd frontend && npm run dev")
    print("\nFor data collection: python backend/scripts/collect_data.py")
    print("For model training: python backend/scripts/train_models.py")
    
    return True


if __name__ == "__main__":
    setup_sandbox()

