"""Learn Mode Service - Educational crypto assistant"""
from app.utils.chat_utility import get_chat_utility

class LearnChatMode:
    """Service for educational crypto content and learning mode"""
    
    def __init__(self):
        self.chat_util = get_chat_utility()
        
    def generate_flashcards(self, topic: str, user_level: str = "intermediate", count: int = 5) -> dict:
        """Generate flashcards for a topic"""
        prompt = f"""
        create {count} flashcards about "{topic}" for a {user_level} user.
        Return ONLY a raw JSON array of objects with "id", "front", "back" keys.
        Example: [{{"id": 1, "front": "What is Bitcoin?", "back": "A decentralized digital currency..."}}]
        """
        response = self.chat_util.chat(prompt, user_level=user_level)
        
        # Parse JSON from response
        import json
        import re
        try:
            # Extract JSON array
            match = re.search(r'\[.*\]', response, re.DOTALL)
            if match:
                json_str = match.group(0)
                flashcards = json.loads(json_str)
                return {"flashcards": flashcards}
            else:
                # Fallback parsing
                return {"flashcards": []}
        except Exception:
            return {"flashcards": []}

    def generate_quiz(self, topic: str, user_level: str = "intermediate", question_count: int = 3) -> dict:
        """Generate a quiz for a topic"""
        prompt = f"""
        create a {question_count}-question multiple choice quiz about "{topic}" for a {user_level} user.
        Return ONLY a raw JSON array of objects with "id", "question", "options" (dict of A,B,C,D), "correct_answer" (letter), "explanation", "difficulty" (easy/medium/hard).
        """
        response = self.chat_util.chat(prompt, user_level=user_level)
        
        # Parse JSON
        import json
        import re
        try:
            match = re.search(r'\[.*\]', response, re.DOTALL)
            if match:
                json_str = match.group(0)
                questions = json.loads(json_str)
                return {"questions": questions}
            else:
                return {"questions": []}
        except Exception:
            return {"questions": []}

    def grade_quiz(self, quiz_id: str, answers: dict, quiz_data: dict) -> dict:
        """Grade a quiz submission"""
        results = []
        correct_count = 0
        
        for question in quiz_data.get("questions", []):
            qid = str(question.get("id"))
            # handle both string and int keys in answers
            user_ans = answers.get(qid) or answers.get(int(qid))
            correct_ans = question.get("correct_answer")
            
            is_correct = str(user_ans).upper() == str(correct_ans).upper()
            if is_correct:
                correct_count += 1
                
            results.append({
                "question_id": qid,
                "user_answer": user_ans,
                "correct_answer": correct_ans,
                "is_correct": is_correct,
                "explanation": question.get("explanation")
            })
            
        score = (correct_count / len(quiz_data["questions"])) * 100 if quiz_data["questions"] else 0
        
        return {
            "score_percent": score,
            "results": results
        }

    def get_available_topics(self, user_level: str) -> list:
        return [
            {"id": "bitcoin", "name": "Bitcoin Basics", "description": "Learn about the first cryptocurrency"},
            {"id": "ethereum", "name": "Ethereum & Smart Contracts", "description": "Understanding programmable money"},
            {"id": "defi", "name": "DeFi Fundamentals", "description": "Decentralized Finance explained"},
            {"id": "trading", "name": "Trading 101", "description": "Basics of technical analysis"}
        ]

    def get_learning_progress(self, user_id: str) -> dict:
        # Placeholder for actual persistence
        return {
            "completed_topics": 0,
            "quiz_average": 0,
            "flashcards_reviewed": 0
        }

    def chat(self, user_message: str, context: str = "", symbol: str = "BTC", user_level: str = "intermediate", user_id: str = "default") -> str:
        """Chat interface for learning assistant"""
        
        # Check if user wants flashcards or quiz
        msg_lower = user_message.lower()
        
        if "flashcard" in msg_lower:
            # Extract count if present
            count = 5
            try:
                import re
                count_match = re.search(r'(\d+)\s+flashcards', msg_lower)
                if count_match:
                    count = int(count_match.group(1))
            except:
                pass
            
            topic = symbol if symbol else "Crypto Basics"
            result = self.generate_flashcards(topic, user_level, count)
            flashcards = result.get('flashcards', [])
            
            response = f"Here are {len(flashcards)} flashcards about {topic}:\n\n"
            for fc in flashcards:
                response += f"**Front:** {fc.get('front')}\n**Back:** {fc.get('back')}\n---\n"
            return response
            
        elif "quiz" in msg_lower:
            topic = symbol if symbol else "Crypto Basics"
            result = self.generate_quiz(topic, user_level, 3)
            questions = result.get('questions', [])
            
            response = f"Here is a short quiz about {topic}:\n\n"
            for q in questions:
                response += f"**Q:** {q.get('question')}\n"
                options = q.get('options', {})
                for k, v in options.items():
                    response += f"  {k}) {v}\n"
                response += f"\n*(Answer: {q.get('correct_answer')})*\n---\n"
            return response
            
        # General educational chat
        prompt = f"""
        You are a cryptocurrency tutor.
        The user wants to learn about: {symbol if symbol else "General Crypto"}
        User Request: {user_message}
        User Level: {user_level}
        context: {context}
        
        Provide a clear, educational explanation suitable for a {user_level} learner.
        Use analogies if appropriate.
        """
        
        return self.chat_util.chat(prompt, context=context, user_level=user_level)
