'use client'

import { motion } from 'framer-motion'

export function AgentLoadingState() {
  return (
    <div className="flex items-center gap-2">
      <motion.div
        className="w-2 h-2 bg-blue-500 rounded-full"
        animate={{ scale: [1, 1.2, 1] }}
        transition={{ duration: 0.6, repeat: Infinity, delay: 0 }}
      />
      <motion.div
        className="w-2 h-2 bg-blue-500 rounded-full"
        animate={{ scale: [1, 1.2, 1] }}
        transition={{ duration: 0.6, repeat: Infinity, delay: 0.2 }}
      />
      <motion.div
        className="w-2 h-2 bg-blue-500 rounded-full"
        animate={{ scale: [1, 1.2, 1] }}
        transition={{ duration: 0.6, repeat: Infinity, delay: 0.4 }}
      />
      <span className="ml-2 text-sm text-gray-600 dark:text-gray-400">Processing...</span>
    </div>
  )
}

export function ChartLoadingState() {
  return (
    <div className="flex items-center justify-center h-64">
      <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-blue-500"></div>
    </div>
  )
}

interface ProgressiveDisclosureProps {
  userLevel: 'beginner' | 'intermediate' | 'expert'
  children: React.ReactNode
  detailLevel: 'basic' | 'moderate' | 'comprehensive'
}

export function ProgressiveDisclosure({ userLevel, children, detailLevel }: ProgressiveDisclosureProps) {
  const levels = { beginner: 0, intermediate: 1, expert: 2 }
  const detailLevels = { basic: 0, moderate: 1, comprehensive: 2 }
  
  if (levels[userLevel] >= detailLevels[detailLevel]) {
    return <>{children}</>
  }
  
  return null
}

