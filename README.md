# Advanced Placement Data Analysis

A Streamlit app for exploratory data analysis and prediction on placement datasets. Includes EDA, visualizations, ML model training, export (Excel/PDF/HTML), and sample data generation.

## Features
- Dataset upload (CSV) or use built-in sample data
- Interactive filters, missing-value handling, and pivot tables
- Advanced visualizations (distribution, relationships, correlation heatmaps)
- ML training (Logistic Regression, Random Forest, Gradient Boosting, SVM) with evaluation and feature importance
- Export reports to Excel, PDF, or HTML

## Requirements
- Python 3.8+
- Packages:
  - streamlit
  - pandas
  - numpy
  - matplotlib
  - seaborn
  - scikit-learn
  - reportlab
  - openpyxl
  - Jinja2

You can install all dependencies with:

```
python -m pip install streamlit pandas numpy matplotlib seaborn scikit-learn reportlab openpyxl Jinja2
```

Or create a requirements file and install:

```
pip install -r requirements.txt
```

## Run (Windows)
1. Open PowerShell or VS Code integrated terminal.
2. Change to project directory:
```
cd /d d:\PROJECTS\Placement_EDA
```
3. Run the app:
```
streamlit run app.py
```

## Common error: "No module named 'matplotlib'"
- Ensure you installed matplotlib in the same Python environment used to run Streamlit:
```
python -m pip install matplotlib
```
- In VS Code, confirm the selected Python interpreter (bottom-right) matches the environment where packages are installed.
- Restart the terminal / VS Code after installation.

## Troubleshooting
- If other modules are missing, install them similarly:
```
python -m pip install seaborn pandas scikit-learn reportlab openpyxl streamlit
```
- For permission issues, add `--user` or run terminal as Administrator.

## Notes
- The app auto-generates sample data if no CSV is uploaded.
- For reproducible results, use virtual environments (venv, conda).

## License
MIT

```// filepath: d:\PROJECTS\Placement_EDA\README.md
# Advanced Placement Data Analysis

A Streamlit app for exploratory data analysis and prediction on placement datasets. Includes EDA, visualizations, ML model training, export (Excel/PDF/HTML), and sample data generation.

## Features
- Dataset upload (CSV) or use built-in sample data
- Interactive filters, missing-value handling, and pivot tables
- Advanced visualizations (distribution, relationships, correlation heatmaps)
- ML training (Logistic Regression, Random Forest, Gradient Boosting, SVM) with evaluation and feature importance
- Export reports to Excel, PDF, or HTML

## Requirements
- Python 3.8+
- Packages:
  - streamlit
  - pandas
  - numpy
  - matplotlib
  - seaborn
  - scikit-learn
  - reportlab
  - openpyxl
  - Jinja2

You can install all dependencies with:

```
python -m pip install streamlit pandas numpy matplotlib seaborn scikit-learn reportlab openpyxl Jinja2
```

Or create a requirements file and install:

```
pip install -r requirements.txt
```

## Run (Windows)
1. Open PowerShell or VS Code integrated terminal.
2. Change to project directory:
```
cd /d d:\PROJECTS\Placement_EDA
```
3. Run the app:
```
streamlit run app.py
```

## Common error: "No module named 'matplotlib'"
- Ensure you installed matplotlib in the same Python environment used to run Streamlit:
```
python -m pip install matplotlib
```
- In VS Code, confirm the selected Python interpreter (bottom-right) matches the environment where packages are installed.
- Restart the terminal / VS Code after installation.

## Troubleshooting
- If other modules are missing, install them similarly:
```
python -m pip install seaborn pandas scikit-learn reportlab openpyxl streamlit
```
- For permission issues, add `--user` or run terminal as Administrator.

## Notes
- The app auto-generates sample data if no CSV is uploaded.
- For reproducible results, use virtual environments (venv, conda).

## License
MIT
