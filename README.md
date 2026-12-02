# 🔬 Multi-Agent Research System

An AI-powered **Multi-Agent Research Assistant** built with **LangChain**, **Groq**, **FastAPI**, **Streamlit**, and **Langfuse**. The system automates web research using deterministic search/scraping tools, input/output guardrails, and specialized Writer & Critic LLM chains (minimized to **2 LLM calls per run**).

---

## 🚀 Features

* 🔍 **Search Agent**

  * Searches the web for relevant and up-to-date information.
  * Retrieves trusted sources related to the research topic.

* 📄 **Reader Agent**

  * Extracts and summarizes important information from selected sources.
  * Filters irrelevant content to improve report quality.

* ✍️ **Writer Agent**

  * Generates a detailed, well-structured research report.
  * Produces Markdown-formatted output.

* 🧐 **Critic Agent**

  * Reviews the generated report.
  * Provides feedback on clarity, completeness, accuracy, and overall quality.

* 🎨 **Modern Streamlit Interface**

  * Interactive dashboard
  * Real-time pipeline progress
  * Download generated reports

---

# 🏗️ Architecture

```text
                 User Input
                      │
                      ▼
             🔍 Search Agent
                      │
                      ▼
             📄 Reader Agent
                      │
                      ▼
             ✍️ Writer Agent
                      │
                      ▼
             🧐 Critic Agent
                      │
                      ▼
          Final Research Report
```

---

# 🛠️ Tech Stack

| Technology    | Purpose                      |
| ------------- | ---------------------------- |
| Python        | Programming Language         |
| FastAPI       | REST API & Rate Limiting     |
| Streamlit     | Frontend UI                  |
| LangChain     | LLM Orchestration            |
| Groq          | Large Language Model         |
| Tavily Search | Web Search                   |
| BeautifulSoup | Web Scraping                 |
| PyPDF         | PDF Extraction               |
| Pydantic      | Input/Output Guardrails      |
| Langfuse      | Observability & Score Tracing|

---

# 📂 Project Structure

```text
Multi_Agent_Research_System/
│
├── api.py                 # FastAPI Backend (/health, /research)
├── app.py                 # Streamlit Application
├── agents.py              # Deterministic Search/Reader & Writer/Critic Chains
├── pipeline.py            # Unified Research Pipeline (2 LLM calls/run)
├── guardrails.py          # Input Sanitization, Grounding Checks & Pydantic Schemas
├── observability.py       # Langfuse Tracing & Score Logging
├── tools.py               # SSRF-Safe Search, HTML Scraper & PDF Reader
├── requirements.txt       # Project Dependencies
├── .env.example           # Environment Variable Template
├── README.md
└── .gitignore
```

---

# ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/JayPinage/Multi_Agent_Research_System.git
```

Move into the project directory

```bash
cd Multi_Agent_Research_System
```

Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment

### Windows

```bash
.venv\Scripts\activate
```

### Linux / macOS

```bash
source .venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# 🔑 Environment Variables

Create a `.env` file in the project root.

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key

# Optional: Langfuse Observability
LANGFUSE_PUBLIC_KEY=your_langfuse_public_key
LANGFUSE_SECRET_KEY=your_langfuse_secret_key
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

---

# ▶️ Run the Application

### Option 1: Streamlit UI

```bash
streamlit run app.py
```

Starts locally at `http://localhost:8501`.

### Option 2: FastAPI Backend

```bash
uvicorn api:app --reload
```

Interactive Swagger docs available at `http://localhost:8000/docs`.

---

# 📸 Workflow

1. Enter a research topic.
2. Search Agent gathers relevant web information.
3. Reader Agent extracts useful content.
4. Writer Agent generates a detailed report.
5. Critic Agent evaluates the report.
6. Download the generated report in Markdown format.

---

# 📈 Future Improvements

* PDF Export
* Multi-source summarization
* Citation generation
* Memory-enabled agents
* Report history
* Multi-language support
* Additional LLM providers
* Interactive chat mode
---
# 🤝 Contributing

Contributions are welcome!

1. Fork the repository
2. Create a feature branch
```bash
git checkout -b feature-name
```
3. Commit your changes
```bash
git commit -m "Add feature"
```
4. Push your branch
```bash
git push origin feature-name
```
5. Open a Pull Request.

# 📄 License

This project is intended for educational and portfolio purposes.

# 👨‍💻 Author

**Jay Pinage**

GitHub: https://github.com/JayPinage

---

⭐ If you found this project useful, consider giving it a star.
