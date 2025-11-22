"""Reflection Agent TOON Token"""
from .base_token import BaseToken
from typing import Dict, Any, List
from datetime import datetime

class ReflectionAgentToken(BaseToken):
    """Token containing reflection and improvement recommendations"""
    
    def __init__(
        self,
        evaluation_results: Dict[str, Any],
        comparison_results: Dict[str, Any],
        errors_opportunities: Dict[str, List[str]],
        new_rules: List[Dict[str, Any]],
        performance_improvements: Dict[str, float],
        timestamp: datetime = None
    ):
        super().__init__("ReflectionAgent", timestamp)
        self.evaluation_results = evaluation_results
        self.comparison_results = comparison_results
        self.errors_opportunities = errors_opportunities
        self.new_rules = new_rules
        self.performance_improvements = performance_improvements
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for TOON encoding"""
        data_dict = {
            'timestamp': self.timestamp.isoformat(),
            'agent_name': self.agent_name,
            'evaluation_results': self.evaluation_results,
            'comparison_results': self.comparison_results,
            'errors_opportunities': self.errors_opportunities,
            'new_rules': self.new_rules,
            'performance_improvements': self.performance_improvements,
            'summary': {
                'total_trades_evaluated': self.evaluation_results.get('total_trades', 0),
                'win_rate': self.evaluation_results.get('win_rate', 0.0),
                'new_rules_generated': len(self.new_rules),
                'expected_improvement': self.performance_improvements.get('expected_improvement_pct', 0.0)
            }
        }
        return data_dict

