# Exploratory Data Analysis (EDA) Project

This project provides a reusable framework for Exploratory Data Analysis (EDA) using Python.

## Project Goals

- Ask meaningful questions about the dataset.
- Explore data structure, variables, and types.
- Identify trends, patterns, and anomalies.
- Validate assumptions with statistics and visualizations.
- Detect data quality issues.

## Files

- `eda.py` : Python script for loading data, summarizing it, and generating key EDA outputs.
- `requirements.txt` : Python dependencies.
- `data/` : Folder for dataset files.

## How to Use

1. Place your dataset CSV file in the `data/` folder.
2. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

3. Run the EDA script with your file path:

```bash
python eda.py data/your_dataset.csv
```

## What It Does

- Loads the dataset and reports shape, column types, and missing values.
- Summarizes numeric and categorical variables.
- Generates distribution plots for numeric columns.
- Shows correlation heatmap and missing data patterns.
- Creates visualizations for sales by region, sales by product, profit vs sales, and sales trend over time.
- Saves the plots and a text analysis summary to disk in the `eda_outputs` folder.

## Next Steps

- Add specific hypotheses or business questions.
- Extend the script with domain-specific visualizations.
- Create a Jupyter notebook for narrative EDA and commentary.
