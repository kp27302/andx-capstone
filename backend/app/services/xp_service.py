"""XP and Leveling Service for User Progression Tracking"""
from typing import Dict, Optional
import json
from pathlib import Path
from datetime import datetime
import os


class XPService:
    """Service for tracking user XP, levels, and progression"""
    
    # XP weights for different agent types
    XP_WEIGHTS = {
        'market_agent': 15,
        'news_agent': 10,
        'onchain_agent': 15,
        'trading_agent': 20,
        'general_chat': 10,
        'learn_agent': 10,  # Learning chat XP
        'new_knowledge': 20,  # Bonus for new knowledge gained
        'task_completed': 25,  # Bonus for completing tasks
        # Learning-specific XP
        'flashcard_viewed': 5,  # XP per flashcard viewed
        'quiz_easy': 10,  # XP for easy quiz question
        'quiz_medium': 15,  # XP for medium quiz question
        'quiz_hard': 25,  # XP for hard quiz question
        'quiz_perfect': 50,  # Bonus for perfect quiz score
        'topic_mastered': 100  # Bonus for mastering a topic
    }
    
    # XP required per level (cumulative)
    XP_PER_LEVEL = 100
    
    def __init__(self, user_id: str = "default"):
        """
        Initialize XP service for a user
        
        Args:
            user_id: Unique user identifier
        """
        self.user_id = user_id
        self.data_dir = Path(__file__).parent.parent.parent / "data" / "user_progress"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.data_file = self.data_dir / f"{user_id}_xp.json"
        self._load_data()
    
    def _load_data(self):
        """Load user XP data from file"""
        if self.data_file.exists():
            try:
                with open(self.data_file, 'r') as f:
                    self.data = json.load(f)
            except:
                self.data = self._default_data()
        else:
            self.data = self._default_data()
            self._save_data()
    
    def _default_data(self) -> Dict:
        """Default XP data structure"""
        return {
            'user_id': self.user_id,
            'level': 1,
            'current_xp': 0,
            'total_xp': 0,
            'questions_asked': 0,
            'agent_usage': {
                'market_agent': 0,
                'news_agent': 0,
                'onchain_agent': 0,
                'trading_agent': 0,
                'general_chat': 0,
                'learn_agent': 0
            },
            'knowledge_gained': [],
            'tasks_completed': [],
            # Learning progress tracking
            'flashcards_viewed': 0,
            'quizzes_taken': 0,
            'quizzes_passed': 0,
            'topics_studied': [],
            'learning_streak_days': 0,
            'last_learning_date': None,
            'created_at': datetime.now().isoformat(),
            'last_updated': datetime.now().isoformat()
        }
    
    def _save_data(self):
        """Save user XP data to file"""
        self.data['last_updated'] = datetime.now().isoformat()
        with open(self.data_file, 'w') as f:
            json.dump(self.data, f, indent=2)
    
    def add_xp(
        self,
        agent_type: str,
        question: str,
        new_knowledge: bool = False,
        task_completed: bool = False
    ) -> Dict:
        """
        Add XP for a question/action
        
        Args:
            agent_type: Type of agent used
            question: Question asked
            new_knowledge: Whether new knowledge was gained
            task_completed: Whether a task was completed
        
        Returns:
            Dictionary with updated XP, level, and progress info
        """
        # Base XP from agent type
        xp_gained = self.XP_WEIGHTS.get(agent_type, 5)
        
        # Bonus for new knowledge
        if new_knowledge:
            xp_gained += self.XP_WEIGHTS['new_knowledge']
            if question not in self.data['knowledge_gained']:
                self.data['knowledge_gained'].append(question)
        
        # Bonus for task completion
        if task_completed:
            xp_gained += self.XP_WEIGHTS['task_completed']
            if question not in self.data['tasks_completed']:
                self.data['tasks_completed'].append(question)
        
        # Update stats
        self.data['current_xp'] += xp_gained
        self.data['total_xp'] += xp_gained
        self.data['questions_asked'] += 1
        self.data['agent_usage'][agent_type] = self.data['agent_usage'].get(agent_type, 0) + 1
        
        # Check for level up
        old_level = self.data['level']
        new_level = (self.data['current_xp'] // self.XP_PER_LEVEL) + 1
        
        if new_level > old_level:
            self.data['level'] = new_level
            level_up = True
            # Reset current XP to remainder after level up
            self.data['current_xp'] = self.data['current_xp'] % self.XP_PER_LEVEL
        else:
            level_up = False
        
        self._save_data()
        
        return {
            'xp_gained': xp_gained,
            'current_xp': self.data['current_xp'],
            'total_xp': self.data['total_xp'],
            'level': self.data['level'],
            'level_up': level_up,
            'progress_percent': (self.data['current_xp'] / self.XP_PER_LEVEL) * 100,
            'xp_to_next_level': self.XP_PER_LEVEL - self.data['current_xp']
        }
    
    def get_progress(self) -> Dict:
        """Get current user progress"""
        return {
            'level': self.data['level'],
            'current_xp': self.data['current_xp'],
            'total_xp': self.data['total_xp'],
            'progress_percent': (self.data['current_xp'] / self.XP_PER_LEVEL) * 100,
            'xp_to_next_level': self.XP_PER_LEVEL - self.data['current_xp'],
            'questions_asked': self.data['questions_asked'],
            'agent_usage': self.data['agent_usage'],
            'knowledge_count': len(self.data['knowledge_gained']),
            'tasks_completed_count': len(self.data['tasks_completed']),
            # Learning progress
            'flashcards_viewed': self.data.get('flashcards_viewed', 0),
            'quizzes_taken': self.data.get('quizzes_taken', 0),
            'quizzes_passed': self.data.get('quizzes_passed', 0),
            'topics_studied': self.data.get('topics_studied', []),
            'learning_streak_days': self.data.get('learning_streak_days', 0)
        }
    
    def add_flashcard_xp(self, count: int = 1, topic: str = None) -> Dict:
        """Add XP for viewing flashcards"""
        xp_gained = self.XP_WEIGHTS['flashcard_viewed'] * count
        
        self.data['current_xp'] += xp_gained
        self.data['total_xp'] += xp_gained
        self.data['flashcards_viewed'] = self.data.get('flashcards_viewed', 0) + count
        
        if topic and topic not in self.data.get('topics_studied', []):
            if 'topics_studied' not in self.data:
                self.data['topics_studied'] = []
            self.data['topics_studied'].append(topic)
        
        # Update learning streak
        self._update_learning_streak()
        
        # Check for level up
        level_up = self._check_level_up()
        
        self._save_data()
        
        return {
            'xp_gained': xp_gained,
            'current_xp': self.data['current_xp'],
            'total_xp': self.data['total_xp'],
            'level': self.data['level'],
            'level_up': level_up,
            'flashcards_viewed': self.data['flashcards_viewed']
        }
    
    def add_quiz_xp(self, score_percent: float, difficulty_breakdown: Dict = None, topic: str = None) -> Dict:
        """Add XP for completing a quiz"""
        xp_gained = 0
        
        # Calculate XP based on difficulty breakdown
        if difficulty_breakdown:
            for diff, correct_count in difficulty_breakdown.items():
                weight_key = f'quiz_{diff}'
                if weight_key in self.XP_WEIGHTS:
                    xp_gained += self.XP_WEIGHTS[weight_key] * correct_count
        else:
            # Default: assume medium difficulty
            xp_gained = int(self.XP_WEIGHTS['quiz_medium'] * (score_percent / 100) * 3)
        
        # Perfect score bonus
        if score_percent >= 100:
            xp_gained += self.XP_WEIGHTS['quiz_perfect']
        
        self.data['current_xp'] += xp_gained
        self.data['total_xp'] += xp_gained
        self.data['quizzes_taken'] = self.data.get('quizzes_taken', 0) + 1
        
        if score_percent >= 70:
            self.data['quizzes_passed'] = self.data.get('quizzes_passed', 0) + 1
        
        if topic and topic not in self.data.get('topics_studied', []):
            if 'topics_studied' not in self.data:
                self.data['topics_studied'] = []
            self.data['topics_studied'].append(topic)
        
        # Update learning streak
        self._update_learning_streak()
        
        # Check for level up
        level_up = self._check_level_up()
        
        self._save_data()
        
        return {
            'xp_gained': xp_gained,
            'current_xp': self.data['current_xp'],
            'total_xp': self.data['total_xp'],
            'level': self.data['level'],
            'level_up': level_up,
            'score_percent': score_percent,
            'quizzes_taken': self.data['quizzes_taken'],
            'quizzes_passed': self.data['quizzes_passed']
        }
    
    def _update_learning_streak(self):
        """Update learning streak based on daily activity"""
        today = datetime.now().date().isoformat()
        last_date = self.data.get('last_learning_date')
        
        if last_date:
            from datetime import timedelta
            last = datetime.fromisoformat(last_date).date()
            today_date = datetime.now().date()
            
            if (today_date - last).days == 1:
                # Consecutive day
                self.data['learning_streak_days'] = self.data.get('learning_streak_days', 0) + 1
            elif (today_date - last).days > 1:
                # Streak broken
                self.data['learning_streak_days'] = 1
            # Same day: no change to streak
        else:
            self.data['learning_streak_days'] = 1
        
        self.data['last_learning_date'] = today
    
    def _check_level_up(self) -> bool:
        """Check and handle level up"""
        old_level = self.data['level']
        new_level = (self.data['current_xp'] // self.XP_PER_LEVEL) + 1
        
        if new_level > old_level:
            self.data['level'] = new_level
            self.data['current_xp'] = self.data['current_xp'] % self.XP_PER_LEVEL
            return True
        return False
    
    def reset_progress(self):
        """Reset user progress (for testing)"""
        self.data = self._default_data()
        self._save_data()

