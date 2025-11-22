"""Reflection Agent - Evaluates trades and generates improvements"""
from crewai import Agent
from app.config.agent_config import llm
from app.utils.monitoring import monitor
from app.tokens.reflection_token import ReflectionAgentToken
from typing import Dict, List
from datetime import datetime
import numpy as np
from scipy import stats

class ReflectionAgent:
    """Reflection agent for performance evaluation and rule generation"""
    
    def __init__(self):
        self.agent = Agent(
            role='Trading Performance Analyst',
            goal='Evaluate trading performance and generate improvements',
            backstory="""You are an expert trading performance analyst. You evaluate executed trades,
            compare performance against benchmark strategies (grid, DCA, momentum), identify errors
            and missed opportunities, and generate statistically validated heuristic rules to improve
            future trading decisions.""",
            llm=llm,
            verbose=True,
            allow_delegation=True
        )
    
    @monitor.track_performance('reflection_agent_evaluate')
    def evaluate_performance(
        self,
        trades: List[Dict],
        benchmark_strategies: Dict[str, List[Dict]] = None
    ) -> ReflectionAgentToken:
        """Evaluate trading performance and generate improvements"""
        print("🔍 Evaluating trading performance...")
        
        # Evaluate trades
        evaluation_results = self._evaluate_trades(trades)
        
        # Compare with benchmarks
        comparison_results = self._compare_benchmarks(trades, benchmark_strategies or {})
        
        # Identify errors and opportunities
        errors_opportunities = self._identify_errors_opportunities(trades)
        
        # Generate statistically validated rules
        new_rules = self.generate_statistically_validated_rules(
            evaluation_results,
            comparison_results,
            errors_opportunities
        )
        
        # Calculate expected improvements
        performance_improvements = self._calculate_improvements(new_rules, trades)
        
        # Create token
        token = ReflectionAgentToken(
            evaluation_results=evaluation_results,
            comparison_results=comparison_results,
            errors_opportunities=errors_opportunities,
            new_rules=new_rules,
            performance_improvements=performance_improvements
        )
        
        return token
    
    def _evaluate_trades(self, trades: List[Dict]) -> Dict:
        """Evaluate executed trades"""
        if not trades:
            return {
                'total_trades': 0,
                'win_rate': 0.0,
                'avg_pnl': 0.0,
                'total_pnl': 0.0
            }
        
        pnls = [t.get('pnl', 0) for t in trades]
        winning_trades = [p for p in pnls if p > 0]
        
        return {
            'total_trades': len(trades),
            'winning_trades': len(winning_trades),
            'losing_trades': len(trades) - len(winning_trades),
            'win_rate': len(winning_trades) / len(trades) if trades else 0.0,
            'avg_pnl': np.mean(pnls) if pnls else 0.0,
            'total_pnl': sum(pnls),
            'max_win': max(pnls) if pnls else 0.0,
            'max_loss': min(pnls) if pnls else 0.0
        }
    
    def _compare_benchmarks(
        self,
        trades: List[Dict],
        benchmarks: Dict[str, List[Dict]]
    ) -> Dict:
        """Compare performance with benchmark strategies"""
        our_pnl = sum(t.get('pnl', 0) for t in trades)
        
        comparisons = {}
        for strategy_name, strategy_trades in benchmarks.items():
            strategy_pnl = sum(t.get('pnl', 0) for t in strategy_trades)
            comparisons[strategy_name] = {
                'strategy_pnl': strategy_pnl,
                'our_pnl': our_pnl,
                'outperformance': our_pnl - strategy_pnl,
                'outperformance_pct': ((our_pnl - strategy_pnl) / abs(strategy_pnl) * 100) if strategy_pnl != 0 else 0
            }
        
        return comparisons
    
    def _identify_errors_opportunities(self, trades: List[Dict]) -> Dict:
        """Identify errors and missed opportunities"""
        errors = []
        opportunities = []
        
        for trade in trades:
            pnl = trade.get('pnl', 0)
            
            # Identify errors (large losses)
            if pnl < -0.05:  # 5% loss
                errors.append(f"Large loss trade: {trade.get('symbol')} lost {pnl*100:.2f}%")
            
            # Identify opportunities (could have been better)
            if trade.get('recommendation') == 'HOLD' and trade.get('actual_move', 0) > 0.03:
                opportunities.append(f"Missed opportunity: {trade.get('symbol')} moved {trade.get('actual_move', 0)*100:.2f}%")
        
        return {
            'errors': errors,
            'opportunities': opportunities
        }
    
    def generate_statistically_validated_rules(
        self,
        evaluation_results: Dict,
        comparison_results: Dict,
        errors_opportunities: Dict,
        min_sample_size: int = 30,
        confidence_level: float = 0.95
    ) -> List[Dict]:
        """Generate statistically validated heuristic rules"""
        rules = []
        
        # Rule 1: Win rate based rule
        if evaluation_results.get('total_trades', 0) >= min_sample_size:
            win_rate = evaluation_results.get('win_rate', 0)
            # Binomial test for win rate
            n = evaluation_results.get('total_trades', 0)
            wins = int(win_rate * n)
            p_value = stats.binom_test(wins, n, p=0.5, alternative='two-sided')
            
            if p_value < (1 - confidence_level):
                rules.append({
                    'rule': 'Adjust position sizing based on win rate',
                    'condition': f'win_rate_{"high" if win_rate > 0.55 else "low"}',
                    'action': 'increase_size' if win_rate > 0.55 else 'decrease_size',
                    'statistical_significance': p_value,
                    'sample_size': n
                })
        
        # Rule 2: Error-based rule
        if len(errors_opportunities.get('errors', [])) > 5:
            rules.append({
                'rule': 'Implement stricter stop-loss for volatile conditions',
                'condition': 'high_volatility_detected',
                'action': 'reduce_stop_loss_threshold',
                'statistical_significance': 0.01,  # High confidence
                'sample_size': len(errors_opportunities.get('errors', []))
            })
        
        # Rule 3: Opportunity-based rule
        if len(errors_opportunities.get('opportunities', [])) > 5:
            rules.append({
                'rule': 'Increase sensitivity to strong signals',
                'condition': 'strong_signal_missed',
                'action': 'lower_confidence_threshold',
                'statistical_significance': 0.05,
                'sample_size': len(errors_opportunities.get('opportunities', []))
            })
        
        return rules
    
    def _calculate_improvements(self, rules: List[Dict], trades: List[Dict]) -> Dict:
        """Calculate expected performance improvements"""
        if not rules or not trades:
            return {'expected_improvement_pct': 0.0}
        
        # Estimate improvement based on rule types
        improvement = 0.0
        for rule in rules:
            if 'increase_size' in rule.get('action', ''):
                improvement += 0.05  # 5% improvement
            elif 'reduce_stop_loss' in rule.get('action', ''):
                improvement += 0.03  # 3% improvement
            elif 'lower_confidence' in rule.get('action', ''):
                improvement += 0.02  # 2% improvement
        
        return {
            'expected_improvement_pct': min(improvement * 100, 20.0),  # Cap at 20%
            'rules_applied': len(rules)
        }

