"""Scientific skills configuration for GRU Trading Agent"""
import subprocess
import shutil
import tempfile
from pathlib import Path
from typing import Optional
import os


def download_scientific_skills(
    target_dir: str = "backend/sandbox/.claude/skills",
    github_repo: str = "K-Dense-AI/claude-scientific-skills",
    source_path: str = "scientific-skills",
    branch: str = "main"
) -> None:
    """
    Download all directories from the scientific-skills folder in the GitHub repository
    and place them in the target directory using git clone.
    
    Args:
        target_dir: Local directory to save the skills to
        github_repo: GitHub repository in format "owner/repo"
        source_path: Path within the repo to download from
        branch: Git branch to download from
    """
    target_path = Path(target_dir)
    target_path.mkdir(parents=True, exist_ok=True)
    
    # Create a temporary directory
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        repo_url = f"https://github.com/{github_repo}.git"
        
        try:
            # Clone the repository with depth 1 for faster download
            print("Cloning Claude Scientific Skills repository (this may take a moment)...")
            subprocess.run(
                ["git", "clone", "--depth", "1", "--branch", branch, repo_url, str(temp_path)],
                check=True,
                capture_output=True,
                text=True
            )
            
            # Path to the scientific-skills folder in the cloned repo
            source_dir = temp_path / source_path
            
            if not source_dir.exists():
                raise FileNotFoundError(f"Source path '{source_path}' not found in repository")
            
            # Copy all skill directories from scientific-skills to target
            print(f"\nCopying skills to {target_path}...")
            skill_count = 0
            
            for skill_dir in source_dir.iterdir():
                if skill_dir.is_dir():
                    dest_dir = target_path / skill_dir.name
                    
                    # Remove existing directory if it exists
                    if dest_dir.exists():
                        shutil.rmtree(dest_dir)
                    
                    # Copy the skill directory
                    shutil.copytree(skill_dir, dest_dir)
                    print(f"  [+] {skill_dir.name}")
                    skill_count += 1
            
            print(f"\nSuccessfully downloaded {skill_count} scientific skills to {target_path.absolute()}")
            
        except subprocess.CalledProcessError as e:
            print(f"Error cloning repository: {e.stderr}")
            raise
        except Exception as e:
            print(f"Error: {e}")
            raise


class SkillsConfig:
    """Configuration for scientific skills used by trading agents"""
    
    # Default paths
    DEFAULT_SKILLS_DIR = "backend/sandbox/.claude/skills"
    GITHUB_REPO = "K-Dense-AI/claude-scientific-skills"
    SOURCE_PATH = "scientific-skills"
    BRANCH = "main"
    
    # Skills relevant to trading agents
    TRADING_RELEVANT_SKILLS = [
        "time_series_analysis",
        "statistical_analysis",
        "data_preprocessing",
        "feature_engineering",
        "model_evaluation",
        "risk_analysis",
        "financial_modeling",
        "sentiment_analysis",
        "data_visualization"
    ]
    
    def __init__(self, skills_dir: Optional[str] = None):
        """
        Initialize skills configuration.
        
        Args:
            skills_dir: Custom directory for skills. If None, uses default.
        """
        self.skills_dir = Path(skills_dir or self.DEFAULT_SKILLS_DIR)
        self.skills_available = False
        self._check_skills()
    
    def _check_skills(self) -> bool:
        """Check if skills are already downloaded"""
        if self.skills_dir.exists() and any(self.skills_dir.iterdir()):
            self.skills_available = True
            return True
        return False
    
    def ensure_skills_downloaded(self, force: bool = False) -> bool:
        """
        Ensure scientific skills are downloaded.
        
        Args:
            force: If True, re-download even if skills exist
            
        Returns:
            True if skills are available, False otherwise
        """
        if self._check_skills() and not force:
            print(f"✅ Scientific skills already available at {self.skills_dir}")
            return True
        
        try:
            download_scientific_skills(
                target_dir=str(self.skills_dir),
                github_repo=self.GITHUB_REPO,
                source_path=self.SOURCE_PATH,
                branch=self.BRANCH
            )
            self.skills_available = True
            return True
        except Exception as e:
            print(f"⚠️ Could not download scientific skills: {e}")
            print("  Continuing without scientific skills...")
            self.skills_available = False
            return False
    
    def get_skill_path(self, skill_name: str) -> Optional[Path]:
        """
        Get path to a specific skill.
        
        Args:
            skill_name: Name of the skill directory
            
        Returns:
            Path to skill directory or None if not found
        """
        skill_path = self.skills_dir / skill_name
        if skill_path.exists() and skill_path.is_dir():
            return skill_path
        return None
    
    def list_available_skills(self) -> list[str]:
        """List all available skills"""
        if not self.skills_available:
            return []
        
        skills = []
        for item in self.skills_dir.iterdir():
            if item.is_dir():
                skills.append(item.name)
        return sorted(skills)
    
    def get_trading_relevant_skills(self) -> dict[str, Path]:
        """
        Get paths to skills relevant for trading agents.
        
        Returns:
            Dictionary mapping skill names to their paths
        """
        relevant_skills = {}
        
        for skill_name in self.TRADING_RELEVANT_SKILLS:
            skill_path = self.get_skill_path(skill_name)
            if skill_path:
                relevant_skills[skill_name] = skill_path
        
        return relevant_skills


# Global skills config instance
_skills_config: Optional[SkillsConfig] = None


def get_skills_config() -> SkillsConfig:
    """Get or create global skills config instance"""
    global _skills_config
    if _skills_config is None:
        _skills_config = SkillsConfig()
    return _skills_config


def initialize_skills(force_download: bool = False) -> bool:
    """
    Initialize scientific skills for the trading agent.
    
    Args:
        force_download: If True, force re-download of skills
        
    Returns:
        True if skills are available, False otherwise
    """
    config = get_skills_config()
    return config.ensure_skills_downloaded(force=force_download)

