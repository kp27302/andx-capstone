'use client'

import { useState } from 'react'
import { X, ChevronRight, Check } from 'lucide-react'

interface TutorialModalProps {
    onComplete: (level: string) => void
}

const agents = [
    { name: 'Market Agent', desc: 'Analyzes price action and technical indicators.' },
    { name: 'Onchain Agent', desc: 'Tracks whale movements and network activity.' },
    { name: 'News Agent', desc: 'Scans global news for market-moving events.' },
    { name: 'Trading Agent', desc: 'Executes strategies and manages portfolio risk.' },
    { name: 'Learn Mode', desc: 'Interactive flashcards and quizzes to master crypto concepts.' },
    { name: 'General Chat', desc: 'Your all-purpose crypto assistant.' }
]

export default function TutorialModal({ onComplete }: TutorialModalProps) {
    const [step, setStep] = useState(1)
    const [selectedLevel, setSelectedLevel] = useState('Intermediate')

    const levels = ['Beginner', 'Intermediate', 'Expert']

    return (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 backdrop-blur-sm">
            <div className="w-[600px] bg-[var(--bg-surface)] border border-[var(--accent-primary)] rounded-2xl p-8 shadow-[0_0_50px_rgba(0,240,255,0.1)] relative overflow-hidden">

                {/* Decorative elements */}
                <div className="absolute top-0 left-0 w-full h-1 bg-gradient-to-r from-[var(--accent-primary)] to-[var(--accent-secondary)]"></div>

                {step === 1 ? (
                    <div className="animate-in fade-in slide-in-from-bottom-4 duration-500">
                        <h2 className="font-[family-name:var(--font-display)] text-3xl font-bold mb-2 uppercase tracking-wide">
                            Welcome to <span className="text-[var(--accent-primary)]">ANDX</span>
                        </h2>
                        <p className="text-[var(--text-secondary)] mb-8">Your intelligent crypto command center.</p>

                        <div className="grid gap-4 mb-8">
                            {agents.map((agent, i) => (
                                <div key={i} className="flex items-center gap-4 p-3 rounded-lg bg-[var(--bg-card)] border border-[var(--border-subtle)]">
                                    <div className="w-2 h-2 rounded-full bg-[var(--accent-primary)]"></div>
                                    <div>
                                        <div className="font-bold text-sm">{agent.name}</div>
                                        <div className="text-xs text-[var(--text-secondary)]">{agent.desc}</div>
                                    </div>
                                </div>
                            ))}
                        </div>

                        <button
                            onClick={() => setStep(2)}
                            className="w-full py-4 bg-[var(--accent-primary)] text-black font-bold uppercase tracking-widest rounded-xl hover:brightness-110 transition-all flex items-center justify-center gap-2"
                        >
                            Next <ChevronRight size={20} />
                        </button>
                    </div>
                ) : (
                    <div className="animate-in fade-in slide-in-from-right-4 duration-500">
                        <h2 className="font-[family-name:var(--font-display)] text-3xl font-bold mb-6 uppercase tracking-wide">
                            Customize Experience
                        </h2>
                        <p className="text-[var(--text-secondary)] mb-8">Select your crypto knowledge level to tailor agent responses.</p>

                        <div className="grid gap-4 mb-8">
                            {levels.map((level) => (
                                <button
                                    key={level}
                                    onClick={() => setSelectedLevel(level)}
                                    className={`p-4 rounded-xl border text-left transition-all flex justify-between items-center ${selectedLevel === level
                                            ? 'border-[var(--accent-primary)] bg-[var(--accent-primary)]/10 text-[var(--accent-primary)]'
                                            : 'border-[var(--border-subtle)] bg-[var(--bg-card)] hover:border-[var(--text-secondary)]'
                                        }`}
                                >
                                    <span className="font-bold">{level}</span>
                                    {selectedLevel === level && <Check size={20} />}
                                </button>
                            ))}
                        </div>

                        <button
                            onClick={() => onComplete(selectedLevel)}
                            className="w-full py-4 bg-[var(--accent-primary)] text-black font-bold uppercase tracking-widest rounded-xl hover:brightness-110 transition-all"
                        >
                            Initialize System
                        </button>
                    </div>
                )}
            </div>
        </div>
    )
}
