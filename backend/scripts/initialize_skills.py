"""Script to initialize scientific skills for trading agents"""
import sys
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config.skills_config import initialize_skills, get_skills_config

def main():
    """Initialize scientific skills"""
    print("=" * 60)
    print("Initializing Scientific Skills for GRU Trading Agent")
    print("=" * 60)
    
    # Initialize skills
    success = initialize_skills(force_download=False)
    
    if success:
        config = get_skills_config()
        skills = config.list_available_skills()
        print(f"\n✅ {len(skills)} skills available:")
        for skill in skills[:10]:  # Show first 10
            print(f"  - {skill}")
        if len(skills) > 10:
            print(f"  ... and {len(skills) - 10} more")
        
        # Show trading-relevant skills
        relevant = config.get_trading_relevant_skills()
        if relevant:
            print(f"\n📊 Trading-relevant skills ({len(relevant)}):")
            for skill_name in relevant.keys():
                print(f"  ✓ {skill_name}")
    else:
        print("\n⚠️ Skills not available, but system will continue to work")
        print("  You can download them later by running this script again")

if __name__ == "__main__":
    main()

