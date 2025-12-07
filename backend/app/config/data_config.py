"""Data collection and training date range configuration"""
from datetime import datetime
from typing import Tuple

class DataConfig:
    """Configuration for data collection and model training"""
    
    # Available Data Range (Jan 1 - Nov 10, 2025)
    DATA_START_DATE = datetime(2025, 1, 1, 0, 0, 0)
    DATA_END_DATE = datetime(2025, 11, 10, 23, 59, 59)
    
    # Training Split: Months 1-7 (Jan 1 - Jul 31)
    TRAINING_START_DATE = datetime(2025, 1, 1, 0, 0, 0)
    TRAINING_END_DATE = datetime(2025, 7, 31, 23, 59, 59)
    
    # Validation Split: Aug 1 - Sep 30 (for early stopping during training)
    VALIDATION_START_DATE = datetime(2025, 8, 1, 0, 0, 0)
    VALIDATION_END_DATE = datetime(2025, 9, 30, 23, 59, 59)
    
    # Test Split: Aug 1 - Nov 10 (full test period as requested)
    TEST_START_DATE = datetime(2025, 8, 1, 0, 0, 0)
    TEST_END_DATE = datetime(2025, 11, 10, 23, 59, 59)
    
    @classmethod
    def get_collection_range(cls) -> Tuple[datetime, datetime]:
        return cls.DATA_START_DATE, cls.DATA_END_DATE
    
    @classmethod
    def get_training_range(cls) -> Tuple[datetime, datetime]:
        return cls.TRAINING_START_DATE, cls.TRAINING_END_DATE
    
    @classmethod
    def get_validation_range(cls) -> Tuple[datetime, datetime]:
        return cls.VALIDATION_START_DATE, cls.VALIDATION_END_DATE
    
    @classmethod
    def get_test_range(cls) -> Tuple[datetime, datetime]:
        return cls.TEST_START_DATE, cls.TEST_END_DATE
    
    @classmethod
    def get_total_days(cls) -> int:
        return (cls.DATA_END_DATE - cls.DATA_START_DATE).days + 1
    
    @classmethod
    def get_training_days(cls) -> int:
        return (cls.TRAINING_END_DATE - cls.TRAINING_START_DATE).days + 1
    
    @classmethod
    def get_validation_days(cls) -> int:
        return (cls.VALIDATION_END_DATE - cls.VALIDATION_START_DATE).days + 1
    
    @classmethod
    def get_test_days(cls) -> int:
        return (cls.TEST_END_DATE - cls.TEST_START_DATE).days + 1
    
    @classmethod
    def get_split_percentages(cls) -> dict:
        total = cls.get_total_days()
        return {
            'train': round((cls.get_training_days() / total) * 100, 1),
            'validation': round((cls.get_validation_days() / total) * 100, 1),
            'test': round((cls.get_test_days() / total) * 100, 1)
        }
    
    @classmethod
    def is_within_range(cls, date: datetime) -> bool:
        return cls.DATA_START_DATE <= date <= cls.DATA_END_DATE
    
    @classmethod
    def print_split_summary(cls):
        print("=" * 60)
        print("Data Split Configuration")
        print("=" * 60)
        print(f"Total Data Range: {cls.DATA_START_DATE.date()} to {cls.DATA_END_DATE.date()}")
        print(f"Total Days: {cls.get_total_days()}")
        print()
        print(f"Training:   {cls.TRAINING_START_DATE.date()} to {cls.TRAINING_END_DATE.date()}")
        print(f"           {cls.get_training_days()} days ({cls.get_split_percentages()['train']}%)")
        print()
        print(f"Validation: {cls.VALIDATION_START_DATE.date()} to {cls.VALIDATION_END_DATE.date()}")
        print(f"           {cls.get_validation_days()} days ({cls.get_split_percentages()['validation']}%)")
        print()
        print(f"Test:       {cls.TEST_START_DATE.date()} to {cls.TEST_END_DATE.date()}")
        print(f"           {cls.get_test_days()} days ({cls.get_split_percentages()['test']}%)")
        print("=" * 60)

