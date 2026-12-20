# CS344 Assignment 04 - Scenarios 1 and 2

## Setup (once)
    python -m venv venv
    venv\Scripts\activate          # Windows   (Mac/Linux: source venv/bin/activate)
    pip install -r requirements.txt

## Scenario 1 - Emergency Response (run in VS Code)
1. Open the `scenario1` folder in VS Code (File > Open Folder).
2. Install the "Python" extension and pick your venv (Ctrl+Shift+P > "Python: Select Interpreter").
3. Open `iers_simulation.py` and press the Run (play) button, or in the VS Code terminal:
       python iers_simulation.py
4. Output: worked example, FCFS vs PRIORITY comparison, 9 test checks, and `strategy_comparison.png`.
   Screenshot the terminal for the report.

## Scenario 2 - Airline Satisfaction (run in Jupyter)
1. Download the dataset: https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction
2. Put `train.csv` and `test.csv` in a folder named `data` next to the notebook (`scenario2/data/`).
3. In a terminal inside `scenario2`:
       jupyter lab
4. Open `Scenario2_Airline_Satisfaction.ipynb` > Run > Run All Cells (about 5-10 min on CPU).
5. Results, plots and saved models appear in `scenario2/outputs/`.

evidences are present for each scenario inside a seperate folder in each scenario 


