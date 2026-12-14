# LLM vs NLI Sentiment Analysis

A Python-based project implementing and exploring two approaches to sentiment classification: Large Language Models (LLMs) and Natural Language Inference (NLI).

## Features
- LLM-based sentiment classification using prompt engineering.
- Zero-shot sentiment classification using NLI.
- Three sentiment categories: Positive, Negative, and Neutral.
- Descriptive candidate labels for NLI classification.
- Interactive command-line interface.

## Technologies
- Python
- Groq API
- OpenAI Python SDK
- GPT-OSS-20B
- Hugging Face Transformers
- DistilBERT-MNLI
- Pipenv

## Project Structure
- `sentimental_analysis.py` – LLM-based sentiment classification using Groq API.
- `analysis_using_NLI.py` – Zero-shot sentiment classification using DistilBERT-MNLI.

## Installation

```bash
git clone https://github.com/aditya24-ai/LLM-vs-NLI-Sentiment-Analysis.git
cd LLM-vs-NLI-Sentiment-Analysis
pipenv install
pipenv shell
```

## Environment Setup

Create a `.env` file and add your Groq API key:

```env
GROQ_API_KEY=your_api_key
```

## Usage

Run LLM-based classification:

```bash
python sentimental_analysis.py
```

Run NLI-based classification:

```bash
python analysis_using_NLI.py
```

## Future Improvements
- Evaluate both approaches using a common labelled dataset.
- Compare accuracy, precision, recall, and F1-score.
- Improve classification of ambiguous and mixed-sentiment text.

## Author
**Aditya Sharma** | [GitHub](https://github.com/aditya24-ai)
