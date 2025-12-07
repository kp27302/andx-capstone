'use client'

import { useState, useRef, useEffect } from 'react'
import { Send, Loader2 } from 'lucide-react'
import { AgentLoadingState } from './LoadingStates'
import axios from 'axios'

interface Message {
  id: string
  role: 'user' | 'assistant'
  content: string
  timestamp: Date
  charts?: any
  tradingData?: any
}

interface ChatInterfaceProps {
  userLevel: 'beginner' | 'intermediate' | 'expert'
}

export default function ChatInterface({ userLevel }: ChatInterfaceProps) {
  const [messages, setMessages] = useState<Message[]>([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const messagesEndRef = useRef<HTMLDivElement>(null)

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }

  useEffect(() => {
    scrollToBottom()
  }, [messages])

  const handleSend = async () => {
    if (!input.trim() || loading) return

    const userMessage: Message = {
      id: Date.now().toString(),
      role: 'user',
      content: input,
      timestamp: new Date()
    }

    setMessages(prev => [...prev, userMessage])
    setInput('')
    setLoading(true)

    // Create placeholder for assistant message
    const assistantMessageId = (Date.now() + 1).toString()
    setMessages(prev => [...prev, {
      id: assistantMessageId,
      role: 'assistant',
      content: '',
      timestamp: new Date()
    }])

    try {
      const response = await fetch(
        `${process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'}/api/chat`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            message: input,
            user_level: userLevel,
            symbol: 'BTC', // Should be dynamic based on context
            agent_type: 'market' // Defaulting to market agent for now
          })
        }
      )

      if (!response.ok) throw new Error(response.statusText)

      const reader = response.body?.getReader()
      const decoder = new TextDecoder()

      if (!reader) return

      let buffer = ''

      while (true) {
        const { done, value } = await reader.read()
        if (done) break

        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split('\n\n')
        buffer = lines.pop() || ''

        for (const line of lines) {
          if (line.startsWith('data: ')) {
            try {
              const event = JSON.parse(line.slice(6))

              if (event.type === 'status') {
                // Could show status updates here
                continue
              }

              if (event.type === 'result') {
                const data = event.data
                setMessages(prev => prev.map(msg =>
                  msg.id === assistantMessageId
                    ? {
                      ...msg,
                      content: data.response,
                      tradingData: data.sentiment_data // Store raw data here
                    }
                    : msg
                ))
              }
            } catch (e) {
              console.error('Error parsing SSE:', e)
            }
          }
        }
      }

    } catch (error: any) {
      setMessages(prev => prev.map(msg =>
        msg.id === assistantMessageId
          ? { ...msg, content: `Error: ${error.message}` }
          : msg
      ))
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="flex flex-col h-[calc(100vh-200px)] bg-white dark:bg-gray-900 rounded-lg shadow-lg">
      {/* Messages */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {messages.length === 0 && (
          <div className="text-center text-gray-500 mt-8">
            <p className="text-lg mb-2">Welcome to Crypto GRU Trading Agent</p>
            <p className="text-sm">Ask me about trading, market analysis, or get recommendations</p>
          </div>
        )}

        {messages.map((message) => (
          <div
            key={message.id}
            className={`flex flex-col ${message.role === 'user' ? 'items-end' : 'items-start'}`}
          >
            <div
              className={`max-w-[80%] rounded-lg p-3 ${message.role === 'user'
                  ? 'bg-blue-500 text-white'
                  : 'bg-gray-200 dark:bg-gray-800 text-gray-900 dark:text-white'
                }`}
            >
              <p className="whitespace-pre-wrap">{message.content}</p>
            </div>

            {/* Raw Data Expander */}
            {message.role === 'assistant' && message.tradingData && (
              <div className="mt-2 max-w-[80%] w-full">
                <details className="bg-gray-100 dark:bg-gray-900 rounded border border-gray-300 dark:border-gray-700">
                  <summary className="cursor-pointer px-3 py-2 text-xs font-mono text-gray-500 hover:text-gray-700 dark:hover:text-gray-300">
                    View Raw Agent Data
                  </summary>
                  <div className="p-3 overflow-x-auto">
                    <pre className="text-xs font-mono text-green-600 dark:text-green-400">
                      {JSON.stringify(message.tradingData, null, 2)}
                    </pre>
                  </div>
                </details>
              </div>
            )}
          </div>
        ))}

        {loading && (
          <div className="flex justify-start">
            <div className="bg-gray-200 dark:bg-gray-800 rounded-lg p-3">
              <AgentLoadingState />
            </div>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* Input */}
      <div className="border-t p-4">
        <div className="flex gap-2">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyPress={(e) => e.key === 'Enter' && handleSend()}
            placeholder="Ask about trading, get recommendations..."
            className="flex-1 px-4 py-2 border rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500 dark:bg-gray-800 dark:text-white"
            disabled={loading}
          />
          <button
            onClick={handleSend}
            disabled={loading || !input.trim()}
            className="px-6 py-2 bg-blue-500 text-white rounded-lg hover:bg-blue-600 disabled:opacity-50 disabled:cursor-not-allowed flex items-center gap-2"
          >
            {loading ? (
              <>
                <Loader2 className="animate-spin" size={20} />
                <span>Sending...</span>
              </>
            ) : (
              <>
                <Send size={20} />
                <span>Send</span>
              </>
            )}
          </button>
        </div>
      </div>
    </div>
  )
}

