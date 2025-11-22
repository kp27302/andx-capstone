'use client'

import { useState } from 'react'
import ChatInterface from '@/components/chat/ChatInterface'
import { ErrorBoundary } from '@/components/chat/ErrorBoundary'

export default function Home() {
  const [userLevel, setUserLevel] = useState<'beginner' | 'intermediate' | 'expert'>('intermediate')

  return (
    <ErrorBoundary>
      <main className="min-h-screen p-4 md:p-8">
        <div className="max-w-6xl mx-auto">
          <div className="mb-6 flex justify-between items-center">
            <h1 className="text-3xl font-bold">Crypto GRU Trading Agent</h1>
            <select
              value={userLevel}
              onChange={(e) => setUserLevel(e.target.value as any)}
              className="px-4 py-2 border rounded-lg bg-white dark:bg-gray-800"
            >
              <option value="beginner">Beginner</option>
              <option value="intermediate">Intermediate</option>
              <option value="expert">Expert</option>
            </select>
          </div>
          <ChatInterface userLevel={userLevel} />
        </div>
      </main>
    </ErrorBoundary>
  )
}

