# An Evidence-Grounded RAG and LLM Framework for Fake News Detection

An AI-powered research project exploring explainable misinformation detection through Natural Language Processing (NLP), Retrieval-Augmented Generation (RAG), Large Language Models (LLMs), and evidence-based fact verification.

<p align="center">
  <strong>Verify claims. Follow the evidence.</strong>
</p>

## Overview

The rapid spread of misinformation across digital platforms presents significant challenges to information reliability and public trust. Traditional machine learning approaches often classify news based on linguistic patterns without independently verifying factual claims against supporting evidence.

This project explores an **Evidence-Grounded and Temporally Aware RAG Framework** that combines machine learning, information retrieval, source assessment, and large language models to support explainable fake news detection.

The framework investigates how relevant evidence can be retrieved, ranked, assessed for credibility and temporal relevance, and used to generate interpretable fact-verification results.

**Project Status:** Research prototype with a deployed Streamlit application. The interface provides claim verification, evidence-retrieval capabilities, and research evaluation features. Experimental and proposed components are distinguished from the functionality currently validated in the application.

## Live Application

The project includes an interactive Streamlit application designed as an evidence-based fact-checking workspace.

**Application:** [Open Live Demo](https://evidence-grounded-fake-news.streamlit.app/)

### Application Features

- **Claim Verification:** Submit factual claims for analysis.
- **Evidence Retrieval:** Explore evidence using web search and retrieval techniques.
- **BM25 Retrieval:** Keyword-based evidence retrieval.
- **Semantic Search:** Retrieve contextually relevant information using Sentence Transformers.
- **Cross-Encoder Reranking:** Experiment with relevance-based evidence ranking.
- **LLM Verification:** Explore language-model-based claim analysis.
- **Research Evaluation:** Upload labeled predictions for model evaluation.
- **Explainability:** Present verification results with supporting evidence and references.

The application is a research prototype. Its results should be independently checked against reliable sources before being treated as factual conclusions.

## Research Objectives

1. Develop a fake news detection system using NLP and machine learning.
2. Investigate sparse, dense, and hybrid evidence retrieval techniques.
3. Incorporate source credibility and temporal relevance into evidence ranking.
4. Explore LLM-based evidence-grounded claim verification.
5. Generate interpretable predictions supported by retrieved evidence.
6. Investigate uncertainty handling and abstention when evidence is insufficient.
7. Compare traditional machine learning, Transformer-based, and RAG-based approaches.

## System Architecture

The intended end-to-end research workflow is:

```text
                 User News Claim
                        |
                        v
              Claim Preprocessing
                        |
                        v
                Evidence Retrieval
                 /            \
                v              v
           BM25 Search     Dense Retrieval
                 \            /
                  Hybrid Ranking
                        |
                        v
               Cross-Encoder
                  Reranking
                        |
                        v
            Source Credibility Analysis
                        |
                        v
             Temporal Relevance Analysis
                        |
                        v
                RAG + LLM
               Verification
                        |
                        v
              Explainable Verdict
                        |
                        v
                Streamlit UI
```

**Note:** This represents the intended research architecture. Individual components have been explored and integrated to varying degrees; it should not be interpreted as confirmation that every stage is fully implemented in the deployed application.

## Technologies Used

| Component | Technology |
|---|---|
| Programming Language | Python |
| Dataset | LIAR |
| Traditional Machine Learning | Logistic Regression, Linear SVM |
| Text Feature Extraction | TF-IDF |
| Transformer Models | DeBERTa-v3-small |
| Sparse Retrieval | BM25 |
| Dense Retrieval | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Reranking | Cross-Encoder |
| Language Model | Qwen2.5-1.5B-Instruct |
| LLM Integration | Groq |
| Evidence Search | Tavily |
| Frontend | Streamlit |
| Development | Kaggle Notebooks |
| Version Control | Git and GitHub |

## Dataset

The research uses the **LIAR dataset**, a publicly available dataset containing statements labeled according to six levels of truthfulness.

The current experimental subset focuses on health-related claims.

### Dataset Distribution

| Dataset Split | Samples |
|---|---:|
| Training | 1,256 |
| Validation | 182 |
| Testing | 143 |
| **Total** | **1,581** |

### Original Six-Class Labels

1. Pants on Fire
2. False
3. Barely True
4. Half True
5. Mostly True
6. True

For binary classification experiments, the first three categories are mapped to **False**, while the remaining three are mapped to **True**.

The application also presents its own verification categories, including True, False, Partially True, Misleading, and Unverified. These should not be confused with the original six dataset labels.

## Project Structure

```text
An-Evidence-Grounded-RAG-and-LLM-Framework-for-Fake-News-Detection/
│
├── rag_backend/
│   └── Backend components and retrieval logic
│
├── streamlit_app/
│   └── Streamlit application and interface
│
├── README.md
├── LICENSE
└── SECURITY.md
```

The directory contents may evolve as the research framework develops.

## Getting Started

### Prerequisites

- Python 3.10 or later (use the version specified by the project dependencies)
- Git
- pip
- Required API credentials for external services, where applicable

### Installation

**1. Clone the repository**

```bash
git clone https://github.com/ravishcodes/An-Evidence-Grounded-RAG-and-LLM-Framework-for-Fake-News-Detection.git
```

**2. Navigate to the project directory**

```bash
cd An-Evidence-Grounded-RAG-and-LLM-Framework-for-Fake-News-Detection
```

**3. Create a virtual environment**

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

On macOS/Linux:

```bash
source venv/bin/activate
```

**4. Install dependencies**

Follow the dependency instructions and requirements files available in the respective project directories.

**5. Configure environment variables**

Create a `.env` file for the required API credentials.

Example:

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
```

Never commit API keys or other sensitive credentials to GitHub.

**6. Run the application**

Follow the application entry-point and run instructions provided in the `streamlit_app/` directory.

## Usage

1. Open the deployed Streamlit application.
2. Enter a specific factual claim.
3. Submit the claim for verification.
4. Review the available retrieval and verification results.
5. Examine the supporting evidence and source references.
6. Use the research evaluation section to evaluate labeled predictions where applicable.

## Research Evaluation

The project investigates the performance of different approaches to misinformation detection:

- Traditional machine learning classifiers.
- Transformer-based text classification.
- Sparse information retrieval.
- Dense semantic retrieval.
- Hybrid retrieval and reranking.
- LLM-based evidence verification.

Evaluation results should be reported only when supported by completed experiments. Comparisons should use consistent datasets, evaluation splits, and metrics.

## Limitations

- The project is an experimental research prototype.
- Retrieved information may be incomplete, outdated, or unreliable.
- Language models may produce incorrect or unsupported conclusions.
- Source credibility and temporal validity require careful evaluation.
- Experimental research components may not all be integrated into the deployed application.
- Automated verdicts should not replace independent fact-checking.

## Future Work

- Complete integration of the end-to-end RAG verification pipeline.
- Improve source credibility assessment.
- Introduce temporal relevance scoring.
- Enhance hybrid retrieval and cross-encoder reranking.
- Improve uncertainty estimation and abstention.
- Expand evaluation across datasets and claim categories.
- Improve citation verification and explainability.

## Responsible Use

This project is intended for research and educational purposes. It should not be used as the sole authority for determining whether information is true or false.

Always verify important claims using multiple credible and up-to-date sources.

## Acknowledgements

- LIAR dataset and its original research contributors.
- Open-source NLP and machine learning libraries.
- Hugging Face and Sentence Transformers.
- Groq and Tavily for their respective services.
- Streamlit for application development and deployment.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

Third-party datasets, models, libraries, and external services remain subject to their respective licenses and terms of use.

---

**Developed by Ravish Aggarwal**

[GitHub](https://github.com/ravishcodes) | [LinkedIn](https://www.linkedin.com/in/ravish-aggarwal)
