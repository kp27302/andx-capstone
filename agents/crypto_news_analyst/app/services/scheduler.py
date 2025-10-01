"""
Automated scheduling service for data scraping and processing
"""
import asyncio
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.interval import IntervalTrigger
from datetime import datetime
from loguru import logger
from typing import Optional

from .processor import DataProcessor
from ..infra.database import DatabaseManager

class SchedulerService:
    def __init__(self, db_manager: DatabaseManager):
        self.scheduler = AsyncIOScheduler()
        self.processor = DataProcessor(db_manager)
        self.is_running = False
        self.job_id = "crypto_sentiment_job"
    
    async def start(self, interval_minutes: int = 30):
        """Start the automated scheduler"""
        if self.is_running:
            logger.warning("Scheduler is already running")
            return
        
        # Add the job
        self.scheduler.add_job(
            self._run_processing_job,
            trigger=IntervalTrigger(minutes=interval_minutes),
            id=self.job_id,
            name="Crypto Sentiment Processing",
            max_instances=1,  # Prevent overlapping runs
            replace_existing=True
        )
        
        # Start the scheduler
        self.scheduler.start()
        self.is_running = True
        
        logger.info(f"Scheduler started with {interval_minutes} minute intervals")
        
        # Run immediately on start
        await self._run_processing_job()
    
    async def stop(self):
        """Stop the scheduler"""
        if not self.is_running:
            logger.warning("Scheduler is not running")
            return
        
        self.scheduler.shutdown()
        self.is_running = False
        logger.info("Scheduler stopped")
    
    async def _run_processing_job(self):
        """Run the data processing job"""
        logger.info("Starting scheduled data processing job")
        start_time = datetime.utcnow()
        
        try:
            result = await self.processor.run_full_pipeline()
            
            end_time = datetime.utcnow()
            duration = (end_time - start_time).total_seconds()
            
            logger.info(f"Scheduled job completed in {duration:.2f} seconds")
            logger.info(f"Processed: {result.get('total_processed', 0)} items")
            logger.info(f"Errors: {result.get('errors', 0)}")
            
        except Exception as e:
            logger.error(f"Scheduled job failed: {e}")
    
    async def run_manual_job(self) -> dict:
        """Manually trigger a processing job"""
        logger.info("Running manual data processing job")
        return await self.processor.run_full_pipeline()
    
    def get_scheduler_status(self) -> dict:
        """Get current scheduler status"""
        jobs = self.scheduler.get_jobs()
        job_status = None
        
        if jobs:
            job = jobs[0]
            job_status = {
                'id': job.id,
                'name': job.name,
                'next_run_time': job.next_run_time.isoformat() if job.next_run_time else None,
                'is_running': self.is_running
            }
        
        return {
            'is_running': self.is_running,
            'job': job_status,
            'processor_stats': self.processor.get_processing_stats()
        }
    
    def update_interval(self, interval_minutes: int):
        """Update the scheduling interval"""
        if not self.is_running:
            logger.warning("Scheduler is not running")
            return
        
        # Remove existing job
        self.scheduler.remove_job(self.job_id)
        
        # Add new job with updated interval
        self.scheduler.add_job(
            self._run_processing_job,
            trigger=IntervalTrigger(minutes=interval_minutes),
            id=self.job_id,
            name="Crypto Sentiment Processing",
            max_instances=1,
            replace_existing=True
        )
        
        logger.info(f"Scheduler interval updated to {interval_minutes} minutes")

# Global scheduler instance
scheduler_service = None

def initialize_scheduler(db_manager: DatabaseManager):
    """Initialize global scheduler service"""
    global scheduler_service
    scheduler_service = SchedulerService(db_manager)
    return scheduler_service
