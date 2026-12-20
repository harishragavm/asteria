/**
 * ASTERIA Dashboard Mock Data
 *
 * NOTE: This file isolates mock sample data used during Phase 01 / Phase 02 frontend development
 * prior to FastAPI backend connection. All fields mirror the future API schema.
 * Real user data will be sourced from `/api/v1/user/learning-stats` and `/api/v1/sessions/recent`.
 */

export const MOCK_USER_LEARNING_DATA = {
  level: 'B2 · Upper Intermediate',
  targetGoal: {
    currentMinutes: 18,
    targetMinutes: 25,
    percentage: 72,
    streakDays: 6
  },
  speakingProgress: {
    overallScore: 76,
    levelName: 'Level B2 Benchmark',
    dimensions: [
      { name: 'Phonetic Clarity', score: 94, color: '#FF573D' },
      { name: 'Spontaneous Fluency', score: 89, color: '#3155DB' },
      { name: 'Lexical Diversity', score: 82, color: '#FFD84D' },
      { name: 'Cadence & Pacing', score: 91, color: '#B8E34B' }
    ]
  },
  continueSession: {
    id: 'sess-active-04',
    title: 'Navigating Executive Cross-Examination',
    track: 'Spontaneous Fluency · Unit 03',
    progress: 65,
    estimatedMinutesRemaining: 12,
    route: '/practice/presentation',
    lastPracticed: 'Yesterday at 5:40 PM',
    moduleCount: 'Lesson 4 of 6'
  },
  quickPracticeOptions: [
    {
      id: 'daily-conversation',
      index: '01',
      title: 'Conversation',
      subtitle: 'Daily Discourse',
      tag: 'Spontaneous',
      colorTheme: 'yellow', // #FFD84D
      description: 'Engage in natural, unscripted discourse with calibrated pacing and casual idioms.',
      route: '/practice/daily-conversation',
      iconName: 'MessageSquare',
      duration: '10–15 min'
    },
    {
      id: 'job-interview',
      index: '02',
      title: 'Interview',
      subtitle: 'Executive STAR',
      tag: 'Professional',
      colorTheme: 'electric-blue', // #3155DB
      description: 'Simulate high-stakes behavioral and leadership questions with structured STAR delivery.',
      route: '/practice/job-interview',
      iconName: 'Briefcase',
      duration: '15–20 min'
    },
    {
      id: 'group-discussion',
      index: '03',
      title: 'Group Discussion',
      subtitle: 'Collaboration',
      tag: 'Debate',
      colorTheme: 'lime', // #B8E34B
      description: 'Practice respectful interjections, framing arguments, and diplomatic consensus building.',
      route: '/practice/group-discussion',
      iconName: 'Users',
      duration: '15 min'
    },
    {
      id: 'presentation',
      index: '04',
      title: 'Presentation',
      subtitle: 'Pitch & Delivery',
      tag: 'Rhetoric',
      colorTheme: 'coral', // #FF573D
      description: 'Deliver compelling opening hooks, narrative cadence, and decisive vocal dynamics.',
      route: '/practice/presentation',
      iconName: 'Presentation',
      duration: '12–18 min'
    }
  ],
  recentActivity: [
    {
      id: 'act-01',
      title: 'Strategic Briefing Delivery',
      category: 'Presentation',
      date: 'Today, 10:15 AM',
      duration: '18 min',
      scores: {
        clarity: 94,
        fluency: 89
      },
      tagColor: '#FF573D',
      summary: 'Strong acoustic clarity; excellent pacing through analytical points.'
    },
    {
      id: 'act-02',
      title: 'Technical Architect Interview',
      category: 'Interview',
      date: 'Yesterday, 3:30 PM',
      duration: '22 min',
      scores: {
        clarity: 91,
        fluency: 86
      },
      tagColor: '#3155DB',
      summary: 'Concise STAR methodology; slight hesitation during tradeoff justifications.'
    },
    {
      id: 'act-03',
      title: 'Resolving Architectural Disagreements',
      category: 'Conversation',
      date: 'Oct 29, 2026',
      duration: '15 min',
      scores: {
        clarity: 89,
        fluency: 92
      },
      tagColor: '#FFD84D',
      summary: 'High spontaneous fluency; good use of diplomatic softening phrases.'
    },
    {
      id: 'act-04',
      title: 'Quarterly Planning Alignment',
      category: 'Group Discussion',
      date: 'Oct 27, 2026',
      duration: '20 min',
      scores: {
        clarity: 92,
        fluency: 88
      },
      tagColor: '#B8E34B',
      summary: 'Effective rhetorical markers; handled interjections with composure.'
    }
  ]
};

export const MOCK_PRACTICE_SCENARIOS = {
  'daily-conversation': {
    title: 'Daily Conversation',
    type: 'Spontaneous Discourse',
    topic: 'Discussing Technological Shifts with Colleagues',
    objective: 'Express nuanced opinions on AI automation without relying on conversational crutches.',
    prompt: 'Your colleague asks: "Do you believe our quarterly roadmap should allocate more engineering hours to automated workflows, or should we protect individual craft?" Give a balanced 2-minute response.',
    recommendedDuration: '15 min'
  },
  'job-interview': {
    title: 'Job Interview',
    type: 'Executive Behavioral Simulation',
    topic: 'Cross-Functional Conflict & Resolution',
    objective: 'Demonstrate leadership diplomacy and decisive articulation using the STAR framework.',
    prompt: 'The panel asks: "Describe a moment where two senior stakeholders gave you mutually conflicting directives. How did you resolve the friction and realign the project timeline?"',
    recommendedDuration: '20 min'
  },
  'group-discussion': {
    title: 'Group Discussion',
    type: 'Collaborative Debate',
    topic: 'Remote vs. Hybrid Workplace Productivity',
    objective: 'Politely interject into a debate, acknowledge prior points, and introduce counter-evidence.',
    prompt: 'A peer asserts: "Fully remote teams inevitably suffer from cultural erosion." Formulate an interjection: "While I recognize that concern, empirical evidence indicates..." and defend intentional asynchronous collaboration.',
    recommendedDuration: '15 min'
  },
  'presentation': {
    title: 'Presentation Practice',
    type: 'Rhetoric & Delivery',
    topic: 'Executive Board Proposal Opening',
    objective: 'Deliver an authoritative opening hook with calibrated vocal dynamics and downward cadence.',
    prompt: 'Deliver the opening 90 seconds of a strategic initiative pitch. Hook your executive audience with a compelling observation, articulate the stakes, and present your thesis with certainty.',
    recommendedDuration: '18 min'
  }
};
