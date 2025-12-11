'use client'

import { useState, useEffect, useRef } from 'react'
import axios from 'axios'
import { ChevronDown, BarChart2, Globe, Activity, Zap, MessageSquare, BookOpen, RotateCcw, CheckCircle, XCircle, ArrowLeft, ArrowRight, Brain, Trophy } from 'lucide-react'
import TutorialModal from '@/components/TutorialModal'

interface Message {
  id: string
  role: 'user' | 'bot'
  content: string
  timestamp: Date
  extraData?: any
  suggestions?: string[]
}

const AGENTS = [
  { id: 'market', name: 'Market Agent', icon: BarChart2, placeholder: "Ask about price action, technical patterns, or market sentiment..." },
  { id: 'onchain', name: 'Onchain Agent', icon: Activity, placeholder: "Ask about whale activity, exchange flows, or network metrics..." },
  { id: 'news', name: 'News Agent', icon: Globe, placeholder: "Ask about latest crypto news, regulatory updates, or macro events..." },
  { id: 'trading', name: 'Trading Agent', icon: Zap, placeholder: "Ask for trading strategies, risk assessment, or portfolio advice..." },
  { id: 'learn', name: 'Learn Mode', icon: BookOpen, placeholder: "Enter a topic (e.g., RSI, MACD, DeFi, Bitcoin)..." },
  { id: 'general', name: 'General Chat', icon: MessageSquare, placeholder: "Ask general questions about blockchain, DeFi, or crypto concepts..." },
]

interface Flashcard {
  id: number;
  question?: string;
  answer?: string;
  flipped: boolean;
  front?: string;
  back?: string;
}

interface QuizQuestion {
  id: number;
  question: string;
  options: { [key: string]: string };
  correct_answer: string;
  explanation: string;
  userAnswer?: string;
}

export default function Home() {
  const [showTutorial, setShowTutorial] = useState(true)
  const [userLevel, setUserLevel] = useState('Intermediate')
  const [messages, setMessages] = useState<Message[]>([
    {
      id: 'welcome',
      role: 'bot',
      content: 'System Online. ANDX Intelligence Layer active.\nConnected to Market, On-Chain, and Sentiment streams.\nHow can I assist you today?',
      timestamp: new Date(),
      suggestions: ['What\'s news about Bitcoin?', 'Show me technical indicators', 'Check on-chain metrics']
    }
  ])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [selectedAgent, setSelectedAgent] = useState(AGENTS[0])
  const [isAgentMenuOpen, setIsAgentMenuOpen] = useState(false)
  const [marketData, setMarketData] = useState({
    btc: 0,
    eth: 0,
    sentiment: 'Loading...'
  })
  const [xpData, setXpData] = useState({
    level: 1,
    current_xp: 0,
    xp_to_next_level: 100,
    progress_percent: 0
  })

  // Learning Mode State
  const [learningMode, setLearningMode] = useState<'idle' | 'loading' | 'flashcards' | 'quiz' | 'results'>('idle')
  const [flashcards, setFlashcards] = useState<Flashcard[]>([])
  const [currentCardIndex, setCurrentCardIndex] = useState(0)
  const [quizQuestions, setQuizQuestions] = useState<QuizQuestion[]>([])
  const [currentQuizIndex, setCurrentQuizIndex] = useState(0)
  const [quizScore, setQuizScore] = useState(0)
  const [learningTopic, setLearningTopic] = useState('')

  const chatContainerRef = useRef<HTMLDivElement>(null)

  // Poll market data
  useEffect(() => {
    const fetchMarketData = async () => {
      try {
        // Use relative URL if NEXT_PUBLIC_API_URL is not set or empty
        const baseUrl = process.env.NEXT_PUBLIC_API_URL || ''
        const response = await axios.get(`${baseUrl}/api/market_status`)
        setMarketData({
          btc: response.data.btc_price || 0,
          eth: response.data.eth_price || 0,
          sentiment: response.data.sentiment || 'Neutral'
        })
      } catch (e) {
        console.error('Market data fetch error', e)
      }
    }

    fetchMarketData()
    const interval = setInterval(fetchMarketData, 30000)
    return () => clearInterval(interval)
  }, [])

  // Fetch XP data
  useEffect(() => {
    const fetchXpData = async () => {
      try {
        const response = await axios.get(`${process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'}/api/xp/progress`)
        if (response.data) {
          setXpData({
            level: response.data.level || 1,
            current_xp: response.data.current_xp || 0,
            xp_to_next_level: response.data.xp_to_next_level || 100,
            progress_percent: response.data.progress_percent || 0
          })
        }
      } catch (e) {
        console.error('XP data fetch error', e)
      }
    }

    fetchXpData()
  }, [messages]) // Refresh XP after each message

  // Auto-scroll
  useEffect(() => {
    if (chatContainerRef.current) {
      chatContainerRef.current.scrollTop = chatContainerRef.current.scrollHeight
    }
  }, [messages, loading])

  const [systemReady, setSystemReady] = useState(false)
  const [initStatus, setInitStatus] = useState('Initializing Core Systems...')

  const checkSystemStatus = async () => {
    try {
      setInitStatus('Connecting to Neural Network...')
      const health = await axios.get(`${process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'}/health`)

      if (health.data.status === 'healthy') {
        setInitStatus('System Operational')

        // Fetch market data in background without blocking
        axios.get(`${process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'}/api/market_status`)
          .then(response => {
            if (response.data) {
              setMarketData({
                btc: response.data.btc_price || 0,
                eth: response.data.eth_price || 0,
                sentiment: response.data.sentiment || 'Neutral'
              })
            }
          })
          .catch(e => console.error('Background market data fetch failed', e))

        return true
      }
    } catch (e) {
      console.error('System check failed', e)
      setInitStatus('Retrying Connection...')
    }
    return false
  }

  const handleTutorialComplete = async (level: string) => {
    setUserLevel(level)
    setShowTutorial(false)

    // Start system check loop
    let attempts = 0
    const checkLoop = setInterval(async () => {
      const isReady = await checkSystemStatus()
      if (isReady || attempts > 20) { // Max 20 attempts (approx 40s)
        clearInterval(checkLoop)
        setSystemReady(true)
      }
      attempts++
    }, 2000)
  }

  // Learning Mode Functions
  const startLearning = async (topic: string) => {
    if (!topic.trim()) return

    setLearningTopic(topic)
    setLearningMode('loading')
    setFlashcards([])
    setQuizQuestions([])
    setCurrentCardIndex(0)
    setCurrentQuizIndex(0)
    setQuizScore(0)

    try {
      // Fetch flashcards and quiz from backend (uses Llama 2 via vLLM)
      const response = await axios.post(
        `${process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'}/api/learn/generate`,
        { topic, user_level: userLevel }
      )

      if (response.data.flashcards) {
        setFlashcards(response.data.flashcards.map((f: any, idx: number) => ({
          ...f,
          id: idx,
          flipped: false
        })))
      }

      if (response.data.quiz) {
        setQuizQuestions(response.data.quiz.map((q: any, idx: number) => ({
          ...q,
          id: idx,
          userAnswer: undefined
        })))
      }

      setLearningMode('flashcards')
    } catch (error) {
      console.error('Learning generation error:', error)
      setLearningMode('idle')
    }
  }

  const flipCard = (index: number) => {
    setFlashcards(prev => prev.map((card, i) =>
      i === index ? { ...card, flipped: !card.flipped } : card
    ))
  }

  const nextCard = () => {
    if (currentCardIndex < flashcards.length - 1) {
      setCurrentCardIndex(prev => prev + 1)
    }
  }

  const prevCard = () => {
    if (currentCardIndex > 0) {
      setCurrentCardIndex(prev => prev - 1)
    }
  }

  const startQuiz = () => {
    setLearningMode('quiz')
    setCurrentQuizIndex(0)
    setQuizScore(0)
  }

  const answerQuiz = async (answer: string) => {
    const currentQ = quizQuestions[currentQuizIndex]
    const isCorrect = answer === currentQ.correct_answer

    setQuizQuestions(prev => prev.map((q, i) =>
      i === currentQuizIndex ? { ...q, userAnswer: answer } : q
    ))

    if (isCorrect) {
      setQuizScore(prev => prev + 1)
    }

    // Move to next question or show results
    setTimeout(() => {
      if (currentQuizIndex < quizQuestions.length - 1) {
        setCurrentQuizIndex(prev => prev + 1)
      } else {
        setLearningMode('results')
        // Award XP
        axios.post(`${process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'}/api/learn/complete`, {
          topic: learningTopic,
          flashcards_viewed: flashcards.length,
          quiz_score: ((quizScore + (isCorrect ? 1 : 0)) / quizQuestions.length) * 100
        }).catch(console.error)
      }
    }, 1500)
  }

  const resetLearning = () => {
    setLearningMode('idle')
    setFlashcards([])
    setQuizQuestions([])
    setCurrentCardIndex(0)
    setCurrentQuizIndex(0)
    setQuizScore(0)
    setLearningTopic('')
    setInput('')
  }

  const handleSend = async (text: string = input) => {
    if (!text.trim() || loading) return

    // Special handling for Learn Mode
    if (selectedAgent.id === 'learn') {
      startLearning(text)
      setInput('')
      return
    }

    const userMsg: Message = {
      id: Date.now().toString() + '-user',
      role: 'user',
      content: text,
      timestamp: new Date()
    }

    setMessages(prev => [...prev, userMsg])
    setInput('')
    setLoading(true)

    // Temporary bot message for streaming
    const tempBotId = Date.now().toString() + '-bot'
    setMessages(prev => [...prev, {
      id: tempBotId,
      role: 'bot',
      content: '',
      timestamp: new Date(),
      extraData: { status: 'Initializing...' }
    }])

    try {
      // Use relative URL for proxy support
      const baseUrl = process.env.NEXT_PUBLIC_API_URL || ''
      const response = await fetch(`${baseUrl}/api/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message: userMsg.content,
          symbol: selectedAgent.id === 'general' ? 'BTC' : (userMsg.content.includes("ETH") ? "ETH" : "BTC"), // TODO: Add asset selector in UI, for now simplistic parsing or default
          agent_type: selectedAgent.id === 'general' ? 'general_chat' : selectedAgent.id === 'learn' ? 'learn_agent' : `${selectedAgent.id}_agent`,
          user_level: userLevel
        })
      })

      const reader = response.body?.getReader()
      const decoder = new TextDecoder()
      let buffer = ''

      if (reader) {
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
                  setMessages(prev => prev.map(msg =>
                    msg.id === tempBotId
                      ? { ...msg, extraData: { ...msg.extraData, status: event.content } }
                      : msg
                  ))
                } else if (event.type === 'result') {
                  const data = event.data
                  setMessages(prev => prev.map(msg =>
                    msg.id === tempBotId
                      ? {
                        ...msg,
                        content: data.response,
                        extraData: {
                          status: null, // Clear status on finish
                          citations: data.citations,
                          indicators: data.sentiment_data
                        },
                        suggestions: data.suggestions
                      }
                      : msg
                  ))
                }
              } catch (e) {
                console.error('Error parsing stream:', e)
              }
            }
          }
        }
      }
    } catch (error) {
      console.error('Chat error:', error)
      setMessages(prev => prev.map(msg =>
        msg.id === tempBotId
          ? { ...msg, content: "Sorry, I encountered an error. Please try again.", extraData: { status: null } }
          : msg
      ))
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="flex h-screen w-full bg-[var(--bg-depth)] text-[var(--text-primary)] font-[family-name:var(--font-body)]">
      {showTutorial && <TutorialModal onComplete={handleTutorialComplete} />}

      {/* System Initialization Overlay */}
      {!showTutorial && !systemReady && (
        <div className="fixed inset-0 z-50 bg-[var(--bg-depth)] flex flex-col items-center justify-center">
          <div className="w-64 h-1 bg-[var(--bg-card)] rounded-full overflow-hidden mb-4">
            <div className="h-full bg-[var(--accent-primary)] animate-[loading_2s_ease-in-out_infinite]"></div>
          </div>
          <div className="font-[family-name:var(--font-display)] text-xl font-bold text-[var(--accent-primary)] animate-pulse">
            ANDX // XORE
          </div>
          <div className="mt-2 text-sm text-[var(--text-secondary)] font-mono">
            {initStatus}
          </div>
        </div>
      )}

      {/* Sidebar */}
      <aside className="w-[300px] bg-[var(--bg-surface)] border-r border-[var(--border-subtle)] p-6 flex flex-col gap-6 z-10">
        <div className="font-[family-name:var(--font-display)] text-2xl font-bold tracking-[0.05em] text-[var(--text-primary)] uppercase flex items-center gap-2 mb-2">
          ANDX <span className="text-[var(--accent-primary)]">//</span> XORE
        </div>

        {/* Level Widget - Dynamic */}
        <div className="bg-[var(--bg-card)] border border-[var(--border-subtle)] rounded-xl p-4">
          <div className="flex justify-between items-center mb-2">
            <span className="text-[var(--accent-primary)] font-bold">Level {xpData.level}</span>
            <span className="text-xs text-[var(--text-secondary)]">{xpData.current_xp}/{xpData.current_xp + xpData.xp_to_next_level} XP</span>
          </div>
          <div className="w-full h-2 bg-black/50 rounded-full overflow-hidden">
            <div
              className="h-full bg-[var(--accent-primary)] shadow-[0_0_10px_var(--accent-primary)] transition-all duration-500"
              style={{ width: `${xpData.progress_percent}%` }}
            ></div>
          </div>
        </div>

        {/* Market Pulse Widget */}
        <div className="relative bg-[var(--bg-card)] border border-[var(--border-subtle)] rounded-xl p-5 overflow-hidden before:content-[''] before:absolute before:top-0 before:left-0 before:w-full before:h-[2px] before:bg-gradient-to-r before:from-[var(--accent-primary)] before:to-transparent">
          <div className="font-[family-name:var(--font-display)] text-xs uppercase text-[var(--text-secondary)] mb-4 tracking-[0.1em]">
            Market Pulse
          </div>
          <div className="flex justify-between items-center mb-3">
            <span className="text-sm text-[var(--text-secondary)]">BTC/USD</span>
            <span className="font-[family-name:var(--font-display)] text-lg font-bold text-[var(--accent-primary)]">
              {marketData.btc ? marketData.btc.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 }) : '---'}
            </span>
          </div>
          <div className="flex justify-between items-center mb-3">
            <span className="text-sm text-[var(--text-secondary)]">ETH/USD</span>
            <span className="font-[family-name:var(--font-display)] text-lg font-bold text-[var(--accent-secondary)]">
              {marketData.eth ? marketData.eth.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 }) : '---'}
            </span>
          </div>
          <div className="flex justify-between items-center mt-4 pt-4 border-t border-[var(--border-subtle)]">
            <span className="text-sm text-[var(--text-secondary)]">Sentiment (FGI)</span>
            <span className="text-sm font-medium text-[var(--text-primary)]">{marketData.sentiment}</span>
          </div>
        </div>
      </aside>

      {/* Main Chat Area */}
      <main className="flex-1 flex flex-col relative">
        {/* Learning Mode UI */}
        {selectedAgent.id === 'learn' && learningMode !== 'idle' ? (
          <div className="flex-1 px-8 md:px-16 py-8 overflow-y-auto flex flex-col items-center justify-center">
            {/* Loading State */}
            {learningMode === 'loading' && (
              <div className="flex flex-col items-center gap-4 animate-pulse">
                <BookOpen size={48} className="text-[var(--accent-primary)]" />
                <p className="text-[var(--text-secondary)] font-mono">Generating learning content for "{learningTopic}"...</p>
                <div className="w-48 h-1 bg-[var(--bg-card)] rounded-full overflow-hidden">
                  <div className="h-full bg-[var(--accent-primary)] animate-[loading_2s_ease-in-out_infinite]"></div>
                </div>
              </div>
            )}

            {/* Flashcards Mode */}
            {learningMode === 'flashcards' && flashcards.length > 0 && (
              <div className="w-full max-w-2xl flex flex-col items-center gap-6">
                <div className="flex items-center gap-4 mb-4">
                  <BookOpen size={24} className="text-[var(--accent-primary)]" />
                  <h2 className="text-xl font-[family-name:var(--font-display)] font-bold text-[var(--text-primary)]">
                    {learningTopic}
                  </h2>
                  <span className="text-sm text-[var(--text-muted)] font-mono">
                    Card {currentCardIndex + 1} of {flashcards.length}
                  </span>
                </div>

                {/* Flashcard */}
                <div
                  onClick={() => flipCard(currentCardIndex)}
                  className="w-full h-64 perspective-1000 cursor-pointer group"
                >
                  <div className={`relative w-full h-full transition-transform duration-500 transform-style-preserve-3d ${flashcards[currentCardIndex]?.flipped ? 'rotate-y-180' : ''}`}>
                    {/* Front */}
                    <div className="absolute inset-0 bg-gradient-to-br from-[var(--bg-card)] to-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-2xl p-8 flex flex-col items-center justify-center backface-hidden shadow-xl">
                      <span className="text-xs text-[var(--accent-tertiary)] uppercase tracking-widest mb-4">Question</span>
                      <p className="text-lg text-[var(--text-primary)] text-center leading-relaxed">
                        {flashcards[currentCardIndex]?.front || flashcards[currentCardIndex]?.question}
                      </p>
                      <span className="text-xs text-[var(--text-muted)] mt-6 group-hover:text-[var(--accent-primary)] transition-colors">
                        Click to reveal answer
                      </span>
                    </div>
                    {/* Back */}
                    <div className="absolute inset-0 bg-gradient-to-br from-[var(--accent-primary)]/20 to-[var(--bg-card)] border border-[var(--accent-primary)]/30 rounded-2xl p-8 flex flex-col items-center justify-center backface-hidden rotate-y-180 shadow-xl">
                      <span className="text-xs text-[var(--accent-primary)] uppercase tracking-widest mb-4">Answer</span>
                      <p className="text-lg text-[var(--text-primary)] text-center leading-relaxed">
                        {flashcards[currentCardIndex]?.back || flashcards[currentCardIndex]?.answer}
                      </p>
                    </div>
                  </div>
                </div>

                {/* Navigation */}
                <div className="flex items-center gap-4">
                  <button
                    onClick={prevCard}
                    disabled={currentCardIndex === 0}
                    className="px-6 py-3 bg-[var(--bg-card)] border border-[var(--border-subtle)] rounded-lg text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:border-[var(--accent-primary)] transition-all disabled:opacity-30 disabled:cursor-not-allowed"
                  >
                    <ArrowLeft size={18} />
                  </button>
                  <div className="flex gap-2">
                    {flashcards.map((_, idx) => (
                      <div
                        key={idx}
                        className={`w-2 h-2 rounded-full transition-colors ${idx === currentCardIndex ? 'bg-[var(--accent-primary)]' : 'bg-[var(--border-subtle)]'}`}
                      />
                    ))}
                  </div>
                  <button
                    onClick={nextCard}
                    disabled={currentCardIndex === flashcards.length - 1}
                    className="px-6 py-3 bg-[var(--bg-card)] border border-[var(--border-subtle)] rounded-lg text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:border-[var(--accent-primary)] transition-all disabled:opacity-30 disabled:cursor-not-allowed"
                  >
                    <ArrowRight size={18} />
                  </button>
                </div>

                {/* Actions */}
                <div className="flex gap-4 mt-4">
                  <button
                    onClick={startQuiz}
                    className="px-8 py-3 bg-[var(--accent-primary)] text-black rounded-lg font-[family-name:var(--font-display)] font-bold text-sm uppercase tracking-wider hover:brightness-110 transition-all"
                  >
                    Take Quiz
                  </button>
                  <button
                    onClick={resetLearning}
                    className="px-8 py-3 bg-[var(--bg-card)] border border-[var(--border-subtle)] rounded-lg text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:border-[var(--accent-primary)] transition-all"
                  >
                    New Topic
                  </button>
                </div>
              </div>
            )}

            {/* Quiz Mode */}
            {learningMode === 'quiz' && quizQuestions.length > 0 && (
              <div className="w-full max-w-2xl flex flex-col items-center gap-6">
                <div className="flex items-center gap-4 mb-4">
                  <Brain size={24} className="text-[var(--accent-secondary)]" />
                  <h2 className="text-xl font-[family-name:var(--font-display)] font-bold text-[var(--text-primary)]">
                    Quiz: {learningTopic}
                  </h2>
                  <span className="text-sm text-[var(--text-muted)] font-mono">
                    Question {currentQuizIndex + 1} of {quizQuestions.length}
                  </span>
                </div>

                {/* Quiz Question */}
                <div className="w-full bg-[var(--bg-card)] border border-[var(--border-subtle)] rounded-2xl p-8 shadow-xl">
                  <p className="text-lg text-[var(--text-primary)] text-center mb-8 leading-relaxed">
                    {quizQuestions[currentQuizIndex]?.question}
                  </p>

                  <div className="grid gap-3">
                    {Object.entries(quizQuestions[currentQuizIndex]?.options || {})
                      .sort(([a], [b]) => a.localeCompare(b))
                      .map(([key, option], idx) => {
                        const currentQ = quizQuestions[currentQuizIndex]
                        const isSelected = currentQ.userAnswer === key // Compare keys
                        const isCorrect = key === currentQ.correct_answer
                        const showResult = currentQ.userAnswer !== undefined

                        return (
                          <button
                            key={key}
                            onClick={() => !showResult && answerQuiz(key)} // Pass key
                            disabled={showResult}
                            className={`w-full px-6 py-4 rounded-xl text-left transition-all ${showResult
                              ? isCorrect
                                ? 'bg-green-500/20 border-green-500/50 text-green-400'
                                : isSelected
                                  ? 'bg-red-500/20 border-red-500/50 text-red-400'
                                  : 'bg-[var(--bg-surface)] border-[var(--border-subtle)] text-[var(--text-muted)]'
                              : 'bg-[var(--bg-surface)] border border-[var(--border-subtle)] text-[var(--text-secondary)] hover:border-[var(--accent-primary)] hover:text-[var(--text-primary)]'
                              } border`}
                          >
                            <span className="font-mono text-xs mr-3 text-[var(--accent-tertiary)]">
                              {key}.
                            </span>
                            {option}
                            {showResult && isCorrect && <CheckCircle size={18} className="inline ml-2" />}
                            {showResult && isSelected && !isCorrect && <XCircle size={18} className="inline ml-2" />}
                          </button>
                        )
                      })}
                  </div>
                </div>

                {/* Progress */}
                <div className="flex gap-2">
                  {quizQuestions.map((q, idx) => (
                    <div
                      key={idx}
                      className={`w-3 h-3 rounded-full transition-colors ${idx === currentQuizIndex
                        ? 'bg-[var(--accent-secondary)]'
                        : q.userAnswer !== undefined
                          ? q.userAnswer === q.correct_answer
                            ? 'bg-green-500'
                            : 'bg-red-500'
                          : 'bg-[var(--border-subtle)]'
                        }`}
                    />
                  ))}
                </div>
              </div>
            )}

            {/* Results Mode */}
            {learningMode === 'results' && (
              <div className="w-full max-w-md flex flex-col items-center gap-6 text-center">
                <div className={`w-24 h-24 rounded-full flex items-center justify-center ${(quizScore / quizQuestions.length) >= 0.7
                  ? 'bg-green-500/20 text-green-400'
                  : 'bg-yellow-500/20 text-yellow-400'
                  }`}>
                  <Trophy size={48} />
                </div>

                <h2 className="text-2xl font-[family-name:var(--font-display)] font-bold text-[var(--text-primary)]">
                  {(quizScore / quizQuestions.length) >= 0.7 ? 'Great Job!' : 'Keep Learning!'}
                </h2>

                <div className="text-4xl font-[family-name:var(--font-display)] font-bold text-[var(--accent-primary)]">
                  {quizScore} / {quizQuestions.length}
                </div>

                <p className="text-[var(--text-secondary)]">
                  You scored {Math.round((quizScore / quizQuestions.length) * 100)}% on the {learningTopic} quiz
                </p>

                <div className="flex gap-4 mt-4">
                  <button
                    onClick={() => {
                      setCurrentQuizIndex(0)
                      setQuizScore(0)
                      setQuizQuestions(prev => prev.map(q => ({ ...q, userAnswer: undefined })))
                      setLearningMode('quiz')
                    }}
                    className="px-8 py-3 bg-[var(--bg-card)] border border-[var(--border-subtle)] rounded-lg text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:border-[var(--accent-primary)] transition-all"
                  >
                    Retry Quiz
                  </button>
                  <button
                    onClick={resetLearning}
                    className="px-8 py-3 bg-[var(--accent-primary)] text-black rounded-lg font-[family-name:var(--font-display)] font-bold text-sm uppercase tracking-wider hover:brightness-110 transition-all"
                  >
                    New Topic
                  </button>
                </div>
              </div>
            )}
          </div>
        ) : (
          <div
            ref={chatContainerRef}
            className="flex-1 px-8 md:px-16 py-8 overflow-y-auto flex flex-col gap-8 scroll-smooth"
          >
            {messages.map((msg) => (
              <div
                key={msg.id}
                className={`flex flex-col max-w-[85%] opacity-0 animate-[reveal_0.6s_var(--ease-out-expo)_forwards] ${msg.role === 'user' ? 'self-end items-end' : 'self-start items-start'
                  }`}
                style={{ animationFillMode: 'forwards' }}
              >
                {msg.role === 'bot' && (
                  <span className="text-[10px] text-[var(--text-muted)] uppercase tracking-widest mb-2 ml-1">ANDX</span>
                )}

                <div className={`px-6 py-5 rounded-2xl text-base leading-relaxed shadow-lg ${msg.role === 'user'
                  ? 'bg-[var(--accent-primary)] text-black rounded-br-sm font-medium'
                  : 'bg-[var(--bg-card)] border border-[var(--border-subtle)] rounded-bl-sm text-[var(--text-primary)]'
                  }`}>

                  {/* Status Update */}
                  {msg.extraData && msg.extraData.status && (
                    <div className="mb-2 flex items-center gap-2 text-[var(--accent-tertiary)] text-sm animate-pulse">
                      <div className="w-2 h-2 rounded-full bg-[var(--accent-tertiary)]"></div>
                      {msg.extraData.status}
                    </div>
                  )}

                  <div className="whitespace-pre-wrap">{msg.content}</div>

                  {/* Render extra data/indicators if present */}
                  {msg.extraData && msg.extraData.indicators && (
                    <div className="mt-4 bg-black/30 border-l-2 border-[var(--accent-secondary)] p-4 font-mono text-sm rounded flex flex-wrap gap-x-6 gap-y-2">
                      {Object.entries(msg.extraData.indicators).map(([key, val]) => (
                        <div key={key} className="flex items-center gap-2">
                          <span className="text-[var(--accent-tertiary)] uppercase text-xs">{key}:</span>
                          <span className="text-[var(--text-primary)] font-bold">{typeof val === 'number' ? (val as number).toFixed(2) : String(val)}</span>
                        </div>
                      ))}
                    </div>
                  )}

                  {/* Render Citations with Advanced Scores */}
                  {msg.extraData && msg.extraData.citations && msg.extraData.citations.length > 0 && (
                    <div className="mt-4 flex flex-col gap-2">
                      <span className="text-[10px] text-[var(--text-muted)] uppercase tracking-widest">Sources & Analysis:</span>
                      <div className="flex flex-wrap gap-2">
                        {msg.extraData.citations.map((cite: any, idx: number) => (
                          <div key={idx} className="w-full">
                            <a
                              href={cite.url}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="flex items-center gap-3 px-4 py-3 bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-lg hover:border-[var(--accent-primary)] transition-all group no-underline"
                            >
                              <div className="flex-1 min-w-0">
                                <div className="text-xs font-medium text-[var(--text-primary)] truncate max-w-[200px] group-hover:text-[var(--accent-primary)]">
                                  {cite.title}
                                </div>
                              </div>

                              {/* Scores */}
                              {cite.scores && (
                                <div className="flex gap-1">
                                  {/* Sentiment Score (NEW) */}
                                  {cite.sentiment && (
                                    <div
                                      className={`text-[10px] px-1.5 py-0.5 rounded font-mono ${cite.sentiment.score > 0.3 ? 'bg-green-500/20 text-green-400'
                                        : cite.sentiment.score < -0.3 ? 'bg-red-500/20 text-red-400'
                                          : 'bg-yellow-500/20 text-yellow-400'
                                        }`}
                                      title={`Sentiment: ${cite.sentiment.label} (${cite.sentiment.score.toFixed(2)})`}
                                    >
                                      😊:{cite.sentiment.score > 0 ? '+' : ''}{cite.sentiment.score.toFixed(2)}
                                    </div>
                                  )}
                                  {/* Novelty */}
                                  <div className={`text-[10px] px-1.5 py-0.5 rounded font-mono ${cite.scores.novelty > 7 ? 'bg-green-500/20 text-green-400' : 'bg-gray-800 text-gray-400'}`} title="Novelty Score">
                                    N:{cite.scores.novelty}
                                  </div>
                                  {/* Latest */}
                                  <div className={`text-[10px] px-1.5 py-0.5 rounded font-mono ${cite.scores.latest > 8 ? 'bg-blue-500/20 text-blue-400' : 'bg-gray-800 text-gray-400'}`} title="Timeliness Score">
                                    L:{cite.scores.latest}
                                  </div>
                                  {/* Spam (Low is good) */}
                                  <div className={`text-[10px] px-1.5 py-0.5 rounded font-mono ${cite.scores.spam < 2 ? 'bg-green-500/20 text-green-400' : 'bg-red-500/20 text-red-400'}`} title="Spam Score">
                                    S:{cite.scores.spam}
                                  </div>
                                </div>
                              )}
                            </a>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Suggestions */}
                  {msg.role === 'bot' && msg.suggestions && (
                    <div className="mt-4 flex flex-wrap gap-2">
                      <span className="text-[10px] text-[var(--text-muted)] uppercase tracking-widest py-2 mr-2 w-full">Suggested Follow-ups:</span>
                      {msg.suggestions.map((suggestion, idx) => (
                        <button
                          key={idx}
                          onClick={() => handleSend(suggestion)}
                          className="px-4 py-2 bg-[var(--bg-card)] border border-[var(--border-subtle)] rounded-lg text-xs text-[var(--text-secondary)] hover:border-[var(--accent-primary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-surface)] transition-all text-left"
                        >
                          {suggestion}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            ))}

          </div>
        )}

        {/* Input Area */}
        <div className="px-8 md:px-16 py-8 bg-gradient-to-t from-[var(--bg-depth)] via-[var(--bg-depth)] to-transparent">
          <div className="bg-[var(--bg-surface)] border border-[var(--border-subtle)] rounded-xl p-2 flex gap-2 items-center shadow-2xl relative">

            {/* Agent Selector */}
            <div className="relative">
              <button
                onClick={() => setIsAgentMenuOpen(!isAgentMenuOpen)}
                className="flex items-center gap-2 px-4 py-3 bg-black/20 rounded-lg text-sm font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors min-w-[160px]"
              >
                <selectedAgent.icon size={16} className="text-[var(--accent-secondary)]" />
                {selectedAgent.name}
                <ChevronDown size={14} className={`ml-auto transition-transform ${isAgentMenuOpen ? 'rotate-180' : ''}`} />
              </button>

              {isAgentMenuOpen && (
                <div className="absolute bottom-full left-0 mb-2 w-[220px] bg-[var(--bg-card)] border border-[var(--border-subtle)] rounded-xl shadow-xl overflow-hidden z-20">
                  {AGENTS.map((agent) => (
                    <button
                      key={agent.id}
                      onClick={() => {
                        setSelectedAgent(agent)
                        setIsAgentMenuOpen(false)
                      }}
                      className={`w-full flex items-center gap-3 px-4 py-3 text-sm text-left hover:bg-[var(--bg-surface)] transition-colors ${selectedAgent.id === agent.id ? 'text-[var(--accent-primary)] bg-[var(--bg-surface)]' : 'text-[var(--text-secondary)]'
                        }`}
                    >
                      <agent.icon size={16} />
                      {agent.name}
                    </button>
                  ))}
                </div>
              )}
            </div>

            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && handleSend()}
              placeholder={selectedAgent.placeholder}
              className="flex-1 bg-transparent border-none px-4 py-3 text-[var(--text-primary)] font-[family-name:var(--font-body)] text-base outline-none placeholder:text-[var(--text-muted)]"
              autoComplete="off"
            />

            <button
              onClick={() => handleSend()}
              className="bg-[var(--accent-primary)] text-black border-none rounded-lg px-8 py-3 font-[family-name:var(--font-display)] font-bold text-sm uppercase tracking-wider cursor-pointer transition-all hover:brightness-110 active:scale-95"
            >
              Send
            </button>
          </div>
        </div>
      </main >

      <style jsx global>{`
        @keyframes reveal {
          to { opacity: 1; transform: translateY(0); }
        }
        @keyframes loading {
          0% { width: 0%; margin-left: 0; }
          50% { width: 100%; margin-left: 0; }
          100% { width: 0%; margin-left: 100%; }
        }
        /* Flashcard 3D Flip */
        .perspective-1000 {
          perspective: 1000px;
        }
        .transform-style-preserve-3d {
          transform-style: preserve-3d;
        }
        .backface-hidden {
          backface-visibility: hidden;
        }
        .rotate-y-180 {
          transform: rotateY(180deg);
        }
      `}</style>
    </div >
  )
}
