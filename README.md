# Redrob Ranker - AI Engineer Candidate Ranking System

This project ranks candidates for the **Senior AI Engineer** role and selects the **top 100 candidates** from a pool of around **100,000 profiles** based on their suitability for the job description.

## How to Run

From the `output/` directory, run:

```bash
python rank.py --candidates ../candidates.jsonl --out ./submission.xlsx
```

The program processes candidates one by one, so it does not load the entire dataset into memory. It works on both `candidates.jsonl` and `candidates.jsonl.gz` files and completes within the required time limit on a CPU-only machine.

The ranked output is written as an `.xlsx` workbook using a small standard-library-only writer (`xlsx_writer.py`) — no third-party packages are required.

## Methodology

Each candidate is assigned a score based on multiple factors that are relevant to the job description.

### Scoring Formula

```text
raw_fit = 0.30*skill + 0.38*title_career + 0.14*experience
        + 0.10*location + 0.08*education

score = raw_fit * behavioral_modifier * honeypot_factor
```

### Features Considered

#### 1. Title and Career Match

This is the most important factor in the ranking process.

Candidates receive higher scores if they have:

* AI Engineer, Machine Learning Engineer, NLP Engineer, or related roles
* Experience building search, ranking, recommendation, or retrieval systems
* Relevant industry experience

Candidates receive lower scores if:

* Their current role is unrelated to AI or software engineering
* Their profile mainly contains service-based work experience
* Their specialization is not aligned with the job requirements

#### 2. Skill Match

Skills are matched against important requirements from the job description, such as:

* Python
* Machine Learning
* NLP
* LLMs
* Retrieval Systems
* Vector Databases
* Ranking and Recommendation Systems

Skills are weighted using:

* Proficiency level
* Endorsements
* Duration of usage

This helps reduce the impact of simple keyword stuffing.

#### 3. Experience

A candidate's experience is compared with the preferred range mentioned in the job description. Profiles closer to the target experience level receive higher scores.

#### 4. Location

Candidates located in preferred cities receive additional points. Candidates willing to relocate are also considered positively.

#### 5. Education

Relevant educational qualifications contribute a smaller portion of the overall score.

### Behavioral Modifier

The score is adjusted based on factors that indicate whether a candidate is likely to be available and responsive, including:

* Last active date
* Recruiter response rate
* Open-to-work status
* Interview completion rate

### Honeypot Detection

Profiles with suspicious or unrealistic information are heavily penalized. Examples include:

* Future employment dates
* Unrealistic career timelines
* Expert-level skills with no recorded experience
* Implausible work history

This helps prevent fake or misleading profiles from appearing in the top results.

## Reasoning Generation

For every selected candidate, a short explanation is generated using only information available in their profile.

The explanation highlights:

* Relevant skills
* Experience
* Career background
* Strengths and concerns identified by the scoring system

No information is invented during this process.

## Project Structure

| File                       | Description                                               |
| -------------------------- | --------------------------------------------------------- |
| `rank.py`                  | Main script for ranking candidates and generating output. |
| `scoring.py`               | Contains scoring functions and profile evaluation logic.  |
| `reasoning.py`             | Generates candidate explanations.                         |
| `xlsx_writer.py`           | Minimal standard-library-only `.xlsx` writer.             |
| `submission.xlsx`          | Final ranked candidate list.                              |
| `submission_metadata.yaml` | Submission metadata file.                                 |
| `requirements.txt`         | Project dependencies.                                     |

## Conclusion

This project provides a transparent and explainable candidate ranking system that evaluates candidates using multiple job-relevant factors. The approach focuses on selecting candidates whose experience, skills, and career background closely match the requirements of the Senior AI Engineer role while reducing the impact of keyword stuffing and suspicious profiles.
