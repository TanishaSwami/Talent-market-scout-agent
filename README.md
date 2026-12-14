# Talent Market Scout

A Python job market research agent built with LangGraph. It takes a hiring request, searches job listings through the Adzuna API, analyses the results with Groq, and produces a market brief in JSON and Markdown.

## Features

- Accepts a job role, location, seniority, work mode, desired skills, currency, date range, and target posting count.
- Asks clarification questions when required details are missing or ambiguous.
- Pauses for answers and resumes the same LangGraph run.
- Searches and deduplicates job listings from Adzuna, with up to two broader searches if results are below the target.
- Analyses posting volume, salary disclosure and ranges, employers, and skills.
- Saves a structured JSON brief and a readable Markdown brief in `output/`.
- Includes a minimal Streamlit interface for submitting requests and answering clarification questions.

## Requirements

- Python 3.11
- An Adzuna API application ID and key
- A Groq API key

## Setup on Windows PowerShell

From the project directory:

```powershell
cd D:\Talent_Agent
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .