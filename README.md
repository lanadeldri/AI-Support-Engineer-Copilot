# AI Support Engineer Copilot

A beginner-friendly Streamlit app that helps support engineers analyze logs, API errors, and troubleshooting guides using the OpenAI API, LangChain, and FAISS.

## What this project does

- Upload one or more PDF runbooks or troubleshooting guides
- Or paste links to online PDFs or troubleshooting web pages
- Paste logs, stack traces, or JSON API error output
- Retrieve the most relevant excerpts from the uploaded PDF
- Generate:
  - a grounded root cause summary
  - recommended troubleshooting steps
  - a customer-facing reply
- Show the supporting source excerpts and page numbers
- Clearly state uncertainty when the evidence is weak

## Tech stack

- Python
- Streamlit
- OpenAI API
- LangChain
- FAISS
- PyPDF
- python-dotenv

## Project files

- `app.py`: Streamlit web app
- `ingest.py`: PDF ingestion and FAISS indexing script for one or more PDFs
- `utils.py`: shared helpers for prompts, environment loading, and model setup
- `requirements.txt`: Python dependencies
- `.env.example`: example environment variables

## Setup instructions

### 1. Create and activate a virtual environment

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install packages

```bash
pip install -r requirements.txt
```

### 3. Set up your `.env` file

Copy the example file:

```bash
cp .env.example .env
```

Then open `.env` and add your real OpenAI API key:

```env
OPENAI_API_KEY=your_openai_api_key_here
APP_PASSWORD=choose_a_shared_password
```

`APP_PASSWORD` is optional for local testing, but recommended if other people will access the app.

## How to run `ingest.py`

You can build the local FAISS vector store from one or more local support PDFs before starting the app:

```bash
python ingest.py /path/to/your_support_guide.pdf
```

Or with multiple guides:

```bash
python ingest.py /path/to/guide_one.pdf /path/to/guide_two.pdf
```

What this does:

- reads the PDF
- extracts text from each page
- splits the text into chunks
- creates embeddings
- saves a local FAISS index in the `vector_store/` folder

## How to run the Streamlit app

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

If `APP_PASSWORD` is set in `.env`, users must enter that password before they can use the app.

## Sample test workflow

1. Start the app with `streamlit run app.py`
2. Upload one or more PDF runbooks or troubleshooting guides, or paste one or more document links
3. Click `Index documents`
4. Wait for the app to switch to the issue analysis screen
5. Paste a sample log, stack trace, or JSON API error into the text box
6. Click `Analyze issue`
7. Review:
   - the likely issue category
   - the root cause summary
   - the troubleshooting steps
   - the customer-facing response
   - the evidence excerpts and page numbers
8. Paste another error log if you want to analyze a new case against the same indexed documents
9. Click `Start new document set` if you want to switch to a different group of PDFs

Example issue text you can test with:

```json
{
  "error": "invalid_api_key",
  "message": "The API key provided is invalid.",
  "status": 401
}
```

## Notes

- The app answers only from the pasted issue text and retrieved document evidence.
- Linked document URLs can be used as additional context sources during indexing.
- If the uploaded guide does not contain enough information, the app says so clearly.
- The vector store is local to your machine.
- This is an MVP for local experimentation and learning.
- The app uses a two-step flow: index documents first, then analyze one or more issue logs against that document set.
- A basic password gate is available through the `APP_PASSWORD` environment variable.
- Keep your `.env` file private so your API key and shared app password stay on the machine running the app.

## Troubleshooting

- If you see an OpenAI API key error, make sure `.env` exists and contains `OPENAI_API_KEY`.
- If indexing fails, check that the PDF contains selectable text. Scanned-image PDFs without text extraction may not work well.
- If a document link fails, make sure it is publicly reachable and returns a normal PDF or HTML page.
- If no evidence is retrieved, try a PDF with clearer troubleshooting content or more specific issue text.
