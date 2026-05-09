# LearnFlow AI - Complete Project Overview

## 📋 Executive Summary

**LearnFlow** is an enterprise-grade, AI-powered study companion designed for Indian students preparing for competitive exams (JEE, NEET, Board Exams). It combines **predictive machine learning** (LSTMs) with **generative AI** (LLMs) to personalize the learning experience, optimize study schedules, and provide intelligent tutoring.

---

## 🎯 Problem Statement

Every student faces three critical challenges:

1. **Forgetting (Memory Decay)** — Understanding a topic today but forgetting it before the exam due to natural forgetting curves
2. **Silent Backlogs** — Topics pile up unnoticed until it's too late to catch up
3. **Wrong Priorities** — Spending time on easy topics while difficult ones are neglected

**LearnFlow solves all three** by combining:
- **Predictive ML** — Anticipates when students will forget topics
- **Backlog Detection** — Monitors topic completion and severity
- **AI Tutoring** — Provides real-time conceptual help via an intelligent Copilot

---

## ✨ Key Features

### 1. 🧠 **Forgetting Curve (Review Scheduler)**
- **LSTM Neural Network** predicts optimal review timing based on Ebbinghaus forgetting curve
- After each quiz, the model predicts when the student will likely forget the topic
- Automatically schedules reviews on the optimal day (not too early, not too late)
- Dashboard displays urgency-sorted review queue

### 2. 📉 **Backlog Severity Predictor**
- Analyzes 14-day study logs using **LSTM** to predict backlog severity (0-10 scale)
- Three severity levels: **Safe** → **Warning** → **Critical**
- Provides actionable recommendations: "Study X chapters/day to catch up"
- Real-time alerts on dashboard

### 3. 📅 **AI Study Plan Generator**
- User inputs exam date
- LLM generates a day-by-day study schedule
- Prioritizes hardest topics first (maximum revision time)
- Adaptive: can be regenerated as student progresses

### 4. 🤖 **AI Study Copilot (RAG-Enhanced)**
- Streaming conversational AI interface
- **Context-aware** — Knows:
  - Student's name, stream, exam goal
  - Current backlog status and severity
  - Past quiz performance and weak topics
  - Upcoming review schedule
- **RAG Pipeline** — Enriches responses with NCERT/study materials
- Dynamically generates variant quiz questions for unlimited practice
- Cites sources when referencing study materials

### 5. 📊 **Advanced Analytics Dashboard**
- **Retention Curves** — Simulates Ebbinghaus forgetting based on recent study
- **Subject Heatmaps** — Visualizes performance across topics and subjects
- **Exam Score Prediction** — Estimates final score based on quiz averages and progress
- **Competitive Rank Prediction** — Estimates rank in a standard population

---

## 🛠 Tech Stack

### **Backend**
| Layer | Technology | Purpose |
|-------|-----------|---------|
| **API Framework** | FastAPI + Uvicorn | High-performance REST API with auto-docs |
| **Database** | SQLite + SQL | Lightweight, embedded persistence |
| **Authentication** | Custom JWT/Session | User auth and token management |

### **Frontend**
| Layer | Technology | Purpose |
|-------|-----------|---------|
| **UI Framework** | React 19 | Modern component-based UI |
| **Build Tool** | Vite | Lightning-fast dev server and bundler |
| **Routing** | React Router v7 | Client-side navigation |
| **HTTP Client** | Axios | API communication |
| **Charts** | Recharts | Data visualization (retention curves, heatmaps) |
| **Styling** | Tailwind CSS / Vanilla CSS | Responsive design |

### **Machine Learning & AI**

#### **Predictive ML (LSTMs)**
| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Framework** | TensorFlow/Keras | Neural network training and inference |
| **Model Type** | LSTM (Long Short-Term Memory) | Sequence prediction for time-series data |
| **Data Processing** | NumPy, Pandas, Scikit-learn | Data preparation, feature engineering, evaluation |
| **Libraries** | TensorFlow, Keras | Model building, training, inference |

#### **Generative AI (LLMs)**
| Component | Technology | Purpose |
|-----------|-----------|---------|
| **LLM Provider** | OpenRouter API | Free/low-cost access to multiple models |
| **Default Model** | Mistral-7B-Instruct:free | Fast, efficient reasoning |
| **SDK** | OpenAI Python SDK | LLM integration (OpenAI-compatible) |
| **Alternative Providers** | Groq, Claude | Optional paid/higher-quality alternatives |

#### **RAG (Retrieval-Augmented Generation)**
| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Framework** | LangChain | RAG pipeline orchestration |
| **Embeddings** | Sentence-Transformers (all-MiniLM-L6-v2) | Convert text to semantic vectors |
| **Vector DB** | ChromaDB | Store and retrieve document chunks |
| **Text Splitter** | LangChain RecursiveCharacterTextSplitter | Break PDFs into contextual chunks |
| **Document Loading** | PyPDF, TextLoader | Parse PDFs, TXT, MD files |

---

## 🏗 Architecture Overview

### **High-Level Flow**

```
┌─────────────────────────────────────────────────────────────────┐
│                       Frontend (React)                          │
│  Dashboard | Analytics | Quiz | StudyLog | StudyPlan | Copilot │
└───────────────────────────┬─────────────────────────────────────┘
                            │ HTTP (Axios)
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                 Backend (FastAPI)                               │
├─────────────────────────────────────────────────────────────────┤
│  Auth Routes  │  Dashboard  │  Quiz  │  Analytics  │  Copilot  │
├─────────────────────────────────────────────────────────────────┤
│                    Database Layer (SQLite)                      │
└───────┬──────────────┬──────────────┬──────────────┬────────────┘
        │              │              │              │
        ▼              ▼              ▼              ▼
   ┌────────┐  ┌──────────┐  ┌─────────────┐  ┌──────────┐
   │ ML/LLM │  │RAG Store │  │ LangChain   │  │OpenRouter│
   │ Models │  │(ChromaDB)│  │ Pipeline    │  │ API      │
   └────────┘  └──────────┘  └─────────────┘  └──────────┘
```

### **Core Modules**

#### **1. `ml/forgetting_inference.py` — Forgetting Curve LSTM**
```python
Purpose: Predict when a student will forget a topic
Input:   Quiz performance history, time gaps, topic difficulty
Output:  Recommended review date
Model:   Pre-trained LSTM
```

**Logic:**
- Ebbinghaus forgetting curve: `R(t) = e^(-t/S)`
- LSTM learns student-specific decay rates
- Accounts for:
  - Quiz score (higher score → longer retention)
  - Time since last review
  - Topic difficulty
  - Student's historical patterns

#### **2. `ml/backlog_inference.py` — Backlog Severity LSTM**
```python
Purpose: Predict backlog severity (0-10 scale)
Input:   14-day study logs (topics covered, study time, score, days skipped)
Output:  Severity score, alert level, catch-up plan
Model:   Pre-trained LSTM
```

**Logic:**
- Tracks 14-day rolling window of study activity
- Detects:
  - Missing daily study streaks
  - Low quiz scores
  - Incomplete topics
- Generates actionable alerts: "Study 5 chapters/day to clear backlog by exam date"

#### **3. `llm.py` — AI Copilot Integration**
```python
Purpose: Streaming conversational AI with context awareness
Input:   Student question + student context (name, backlog, weak topics)
Output:  Streaming markdown response
Provider: OpenRouter (Mistral-7B by default)
```

**Features:**
- **Context Building:**
  - Student metadata (name, stream, exam goal)
  - Real-time backlog alerts
  - Daily review queue
  - Average quiz scores

- **RAG Integration:**
  - Retrieves relevant study material chunks
  - Cites sources: `[1] NCERT Physics Chapter 2`
  - Falls back to pure LLM if no relevant context

#### **4. `rag.py` — RAG Pipeline**
```python
Purpose: Ingest and retrieve study materials
Input:   PDFs, TXT, MD files from rag_sources/
Output:  Context-relevant chunks with metadata
```

**Pipeline:**
1. **Ingestion:**
   - Load PDFs/TXT/MD from `rag_sources/`
   - Split into 800-char chunks (120-char overlap)
   - Tag with metadata: stream, subject, class level, chapter

2. **Embedding:**
   - Convert chunks to vectors (all-MiniLM-L6-v2)
   - Store in ChromaDB

3. **Retrieval:**
   - Semantic search on student query
   - Return top-4 most relevant chunks
   - Inject into Copilot context with citations

---

## 📊 Database Schema

### **Users**
- `id` — Primary key
- `name`, `email`, `password` — Auth credentials
- `stream` — PCM / BiPC / PCMB
- `xp`, `streak` — Gamification

### **Subjects & Topics**
- `subjects` — User's enrolled subjects (Physics, Chemistry, etc.)
- `topics` — Topics per subject with difficulty levels

### **Quiz System**
- `questions` — Question bank (offline + AI-generated)
- `quiz_attempts` — Student quiz submissions with scores, time spent

### **ML Predictions**
- `review_schedule` — LSTM-predicted review dates (filled by `predict_next_review()`)
- `backlog_alerts` — LSTM-predicted severity (filled by `predict_backlog()`)

### **Study Tracking**
- `study_logs` — Daily study activity (topics covered, time, score, days skipped)

---

## 🔑 Important Tasks & Workflows

### **Task 1: Quiz Submission → LSTM Prediction**
```
User submits quiz
    ↓
Backend: /quiz/submit/{user_id}
    ↓
Extract: score, time_spent, difficulty, self_rating
    ↓
LSTM Inference (forgetting_inference.py):
  - Predict probability of forgetting over next 7, 14, 21 days
  - Calculate optimal review date
    ↓
Update: review_schedule table
    ↓
Frontend: Dashboard shows topic in review queue
```

### **Task 2: Daily Study Log → Backlog Detection**
```
User logs study activity
    ↓
Backend: /study-log/{user_id}
    ↓
Extract: topics_covered, study_time, quiz_score, days_skipped
    ↓
Aggregate: 14-day rolling window
    ↓
LSTM Inference (backlog_inference.py):
  - Calculate backlog severity (0-10)
  - Determine alert level (Safe/Warning/Critical)
    ↓
Update: backlog_alerts table
    ↓
Frontend: Dashboard shows alert + catch-up plan
```

### **Task 3: Student Question → RAG-Enhanced Copilot Response**
```
User types: "Explain quantum mechanics"
    ↓
Backend: /copilot/chat/{user_id}
    ↓
1. Build Student Context:
   - Fetch backlog status, review queue, weak topics
   - Format into context string

2. RAG Retrieval:
   - Search ChromaDB for relevant NCERT chunks
   - Get top-4 matches with metadata

3. LLM Generation:
   - Combine: student context + RAG chunks + question
   - Stream response via OpenRouter API
   - Format citations: [1] NCERT Physics Chapter 7

4. Return:
   - Streaming markdown response to frontend
```

### **Task 4: Generate AI Study Plan**
```
User inputs: exam_date, subject_id
    ↓
Backend: /study-plan/{user_id}
    ↓
LLM Prompt Engineering:
  - Calculate days until exam
  - Fetch all topics with difficulty
  - Request: "Create day-by-day schedule prioritizing hardest topics first"
    ↓
LLM Response:
  - Day 1-3: Quantum Mechanics (Hardest)
  - Day 4-6: Thermodynamics (Hard)
  - Day 7+: Kinematics (Easy) + Revision

4. Return:
   - JSON schedule with chapters/day
```

---

## 🧠 ML Model Details

### **LSTM for Forgetting Curve Prediction**

**Model Architecture:**
```
Input Layer:
  - Quiz score (0-100)
  - Time since last review (days)
  - Topic difficulty (1-10)
  - Days since topic first attempted
  
LSTM Layers:
  - 64 units (Layer 1)
  - 32 units (Layer 2)
  
Output Layer:
  - Dense(1) with sigmoid activation → Probability of forgetting
  - Threshold: if P > 0.5 → Schedule review
```

**Training Data:**
- Student quiz attempts history
- Timestamps of reviews
- Quiz scores over time

**Inference Output:**
```python
{
  "next_review_date": "2024-05-15",
  "forgetting_probability": 0.72,
  "recommended_study_time": 45,  # minutes
  "confidence": 0.87
}
```

### **LSTM for Backlog Severity Prediction**

**Model Architecture:**
```
Input Layer (14-day rolling window):
  - Topics covered per day
  - Study time per day
  - Average daily score
  - Days with 0 activity (skipped days)
  - Days until exam
  
LSTM Layers:
  - 64 units (Layer 1)
  - 32 units (Layer 2)
  
Output Layer:
  - Dense(1) with sigmoid → Severity (0-10)
  - Output is multiplied by 10 to scale to 0-10 range
```

**Alert Thresholds:**
- `0-3` → Safe (Green)
- `4-6` → Warning (Orange)
- `7-10` → Critical (Red)

---

## 🔌 API Endpoints

### **Authentication**
```
POST /auth/register
  Request: { name, email, password, stream }
  Response: { user_id, token }

POST /auth/login
  Request: { email, password }
  Response: { user_id, token, user_data }
```

### **Dashboard & Analytics**
```
GET /dashboard/{user_id}
  Response: { summary, review_queue, backlog_alerts, avg_score }

GET /analytics/{user_id}
  Response: { retention_curves, heatmaps, predicted_score, predicted_rank }
```

### **Quiz**
```
GET /quiz/{topic_id}/questions
  Response: [ { id, question, options, answer } ]

POST /quiz/submit/{user_id}
  Request: { topic_id, score, time_spent, self_rating, difficulty }
  Triggers: LSTM forgetting curve prediction
  Response: { next_review_date, backlog_status }
```

### **Study & Plans**
```
POST /study-log/{user_id}
  Request: { subject_id, topics_covered, study_time, quiz_score, days_skipped }
  Triggers: LSTM backlog prediction
  Response: { backlog_severity, alert_level, catch_up_plan }

POST /study-plan/{user_id}
  Request: { subject_id, exam_date, exam_name }
  Triggers: LLM schedule generation
  Response: { schedule: [ { day, chapters, topics } ] }
```

### **Copilot**
```
POST /copilot/chat/{user_id}
  Request: { message }
  Response: Streaming markdown with context + citations
```

### **RAG Admin**
```
POST /rag/ingest
  Request: { paths, stream, subject, class_level }
  Triggers: Document ingestion + embedding
  Response: { indexed_chunks, metadata }

POST /rag/search
  Request: { query }
  Response: { top_k_chunks, source_files, similarity_scores }
```

---

## 📂 Project Structure

```
learnFlow/
├── app.py                          # FastAPI main app + all routes
├── database.py                     # SQLite schema + query logic
├── llm.py                          # LLM Copilot integration
├── rag.py                          # RAG pipeline (ingestion, retrieval)
├── requirements.txt                # Python dependencies
├── .env                            # API keys (OPENROUTER_API_KEY, etc.)
├── learnflow.db                    # SQLite database (auto-created)
│
├── ml/
│   ├── indian_curriculum.py        # Curriculum topics & difficulty maps
│   ├── forgetting_inference.py     # LSTM forgetting curve model
│   ├── backlog_inference.py        # LSTM backlog severity model
│   └── data_generator.py           # Generate synthetic training data
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx                # React Router + Auth context
│   │   ├── pages/
│   │   │   ├── Dashboard.jsx      # Main dashboard (queue, alerts)
│   │   │   ├── Analytics.jsx      # ML metrics & visualizations
│   │   │   ├── Quiz.jsx           # Quiz interface
│   │   │   ├── StudyLog.jsx       # Log study activity
│   │   │   ├── StudyPlan.jsx      # AI study plan display
│   │   │   ├── Subjects.jsx       # Subject management
│   │   │   ├── login.jsx
│   │   │   ├── register.jsx
│   │   │   └── landing.jsx
│   │   └── components/
│   │       ├── CopilotWidget.jsx  # AI chat overlay
│   │       ├── ReviewCard.jsx     # Review queue item
│   │       ├── BacklogAlert.jsx   # Alert display
│   │       ├── StreakBar.jsx      # Gamification
│   │       └── navbar.jsx
│   └── package.json
│
├── scripts/
│   └── ingest_rag.py              # CLI for RAG document ingestion
│
├── rag_sources/                    # Study material directory
│   ├── PCM/Physics/11/
│   ├── PCM/Chemistry/12/
│   ├── BiPC/Biology/11/
│   └── PCMB/...
│
└── rag_store/                      # ChromaDB vector store (auto-created)
```

---

## 🚀 Deployment & Scaling

### **Current Setup**
- **Backend:** Single FastAPI instance on Uvicorn
- **Frontend:** React SPA compiled to static assets
- **Database:** SQLite (suitable for <10k users)
- **ML Inference:** In-process (TensorFlow Lite for speed)

### **Production Considerations**
- **Database:** Migrate to PostgreSQL for concurrency
- **API:** Deploy FastAPI with Gunicorn + Nginx
- **ML Models:** Serve via TensorFlow Serving or ONNX Runtime
- **RAG:** Scale ChromaDB with Qdrant or Pinecone
- **Caching:** Redis for session storage and LLM response caching

---

## 💡 Key Insights for Interviews

### **Why LSTM for Forgetting Curves?**
- LSTMs capture temporal dependencies: recent quizzes matter more than old ones
- Can model non-linear forgetting patterns (some students forget faster)
- Better than simple exponential models for diverse student populations

### **Why RAG for Copilot?**
- Ensures responses are grounded in official curriculum (NCERT)
- Reduces hallucinations vs. pure LLM
- Provides citations → builds student trust

### **Why Multi-Stage ML?**
1. **Forgetting Curve (Per-Topic):** Granular scheduling
2. **Backlog (Subject-Level):** Catch overall progress
3. **LLM (Conversational):** Personalized tutoring at scale

### **Why OpenRouter for LLMs?**
- Free tier for Mistral-7B (fast + capable)
- OpenAI-compatible SDK → easy to swap providers
- No vendor lock-in

---

## 📈 Metrics & Success Criteria

### **User Engagement**
- Daily active users (DAU)
- Topics completed per week
- Quiz attempts per topic

### **Learning Outcomes**
- Average quiz score improvement over time
- Predicted vs. actual exam scores
- Topic retention rates

### **System Performance**
- API response time < 200ms (excluding LLM streaming)
- LSTM inference < 100ms
- RAG retrieval < 500ms

---

## 🔮 Future Enhancements

1. **Spaced Repetition Algorithm** — More sophisticated than Ebbinghaus (SM-2)
2. **Collaborative Learning** — Peer questions & community support
3. **Adaptive Difficulty** — Dynamically adjust quiz difficulty based on performance
4. **Mobile App** — React Native for iOS/Android
5. **Live Tutoring** — Integration with instructor matching
6. **Multimodal Learning** — Video explanations + handwriting recognition

---

## 📚 References

- **Ebbinghaus Forgetting Curve:** `R(t) = e^(-t/S)` where S is strength
- **LSTM Papers:** Hochreiter & Schmidhuber (1997)
- **RAG Papers:** Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"
- **LLM Prompt Engineering:** OpenAI Best Practices

---

**Last Updated:** May 2026  
**Author:** LearnFlow Development Team  
**License:** MIT
