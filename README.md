# IMDb Movies Python Analysis

## Description
This project analyzes a dataset of IMDb top movies from 1980 to 2026 using Python.  
The goal is to explore movie ratings, popularity, genres, runtime patterns, yearly trends, and build a regression model to predict average movie ratings.

The project includes data cleaning, exploratory data analysis (EDA), visualizations, business-style analytical questions, and a machine learning model using linear regression.

---

## Project Objectives
- Explore the distribution and quality of IMDb top movies
- Identify the highest-rated movies using both raw and weighted ranking
- Analyze how movie ratings and movie counts evolve over time
- Evaluate which genres are most frequent, best rated, and most popular
- Study runtime patterns and their relationship with movie ratings
- Analyze popularity using vote counts
- Build a regression model to predict `average_rating`

---

## Dataset
The dataset contains IMDb top movies from 1980 to 2026 and includes the following variables:

- `title` → movie title
- `year` → release year
- `runtime_minutes` → movie duration in minutes
- `genres` → movie genres
- `average_rating` → IMDb average rating
- `num_votes` → number of IMDb votes
- `imdb_url` → IMDb movie link

---

## Tools and Libraries
- **Python**
- **Pandas**
- **NumPy**
- **Matplotlib**
- **Scikit-learn**
- **Pathlib**
- **OpenPyXL**

---

## Project Structure
```bash
imdb-movies-python-analysis/
│
├── data/
│   └── imdb_top_movies_1980_2026.csv
│
├── src/
│   └── imdb_analysis.py
│
├── images/
│   ├── movies_per_year.png
│   ├── rating_per_year.png
│   ├── top_genres_count.png
│   ├── top_genres_rating.png
│   ├── top_genres_votes.png
│   ├── runtime_vs_rating.png
│   ├── votes_vs_rating.png
│   ├── log_votes_vs_rating.png
│   └── real_vs_predicted_rating.png
│
├── results/
│   ├── imdb_analysis_results.xlsx
│   ├── top_rating_movies.csv
│   ├── top_weighted_movies.csv
│   ├── genre_summary.csv
│   ├── model_metrics.csv
│   └── conclusions.csv
│
└── README.md
