# AI Hiring Manager (Proof of Concept)

A retrieval-augmented (RAG) hiring assistant. You enter a role, and it retrieves the matching job description, hiring policies and resume passages, then asks an LLM for ranked candidates with strengths, gaps and a fit score out of 10. Output is advisory; hiring decisions need human review.

## How it works
1. `injest.py` loads PDF and TXT files from `docs/`, splits them into 500-character chunks (50 overlap) and indexes them in ChromaDB using `all-MiniLM-L6-v2` embeddings.
2. `query.py` retrieves 2 job-description chunks, 2 policy chunks and up to 8 resume chunks. Resume chunks are kept only if their distance score is below 1.2 (lower is better).
3. The retrieved context goes to `gpt-4o-mini` (temperature 0). If no resume chunk passes the threshold, it reports that no suitable candidate was found.
4. `app.py` provides the Streamlit interface.

## Files
| Path | Purpose |
|---|---|
| `src/injest.py` | Builds the vector index |
| `src/query.py` | Retrieval, prompt and LLM call |
| `src/app.py` | Streamlit app |
| `docs/job_descriptions/` | Job descriptions |
| `docs/policies/` | Hiring and AI usage policies |
| `AI_Hiring_Manager_Interview.html` | Written walkthrough of the design |
| `requirements.txt` | Dependencies |

## Setup
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
echo "OPENAI_API_KEY=your-key" > .env
```
Create `docs/resumes/` and add resumes as PDF or TXT. The folder is excluded from Git.

## Usage
```bash
python src/injest.py             # build the index
streamlit run src/app.py         # open the app
```
Delete `chroma_db/` before rebuilding the index, to avoid duplicate chunks.

## Limitations
- Retrieved resume text is sent to the OpenAI API and partly printed to the console. Use synthetic or consented data only.
- The 1.2 threshold has not been calibrated against labelled examples.
- No fairness or bias testing has been implemented.
- Both scripts require `OPENAI_API_KEY`, although indexing runs locally.
