# Employee Attrition Predictor

**A tool that predicts which employees might quit, explains why in plain English, and runs as a simple web app HR can use.**

**Tools:** Python · pandas · scikit-learn · NetworkX · SHAP · Flask · Docker

> Final project for MSBA 307 (AI for Data Security, Integrity & Risk Mitigation), M.S. Business Analytics, Golden Gate University, Fall 2025.
>
> **Full write-up:** [Final paper (PDF)](docs/MSBA_307_Final_Paper.pdf)

---

## The problem in one paragraph

When a good employee quits, the company pays for it: recruiting, training a replacement and lost productivity can cost up to 50-60% of that person's salary. Most companies only find out why people left during exit interviews, after it's too late. I wanted to give HR an early warning, so they can talk to at-risk employees **before** they decide to leave.

## Project at a glance

| What I did | How I did it | Why it matters |
|---|---|---|
| Built a model that predicts who might quit | Trained a machine learning model on 1,470 employee records | HR can focus retention efforts on the people most likely to leave |
| Made every prediction explainable | Used SHAP to show which factors raised or lowered each person's risk | Managers can see *why* someone is flagged, not just a score |
| Turned it into a working app | Built a web form with Flask and packaged it with Docker | Non-technical users can get a prediction in under a second |
| Kept it fair and honest | Removed gender from the model and reported its weak spots openly | Lowers bias risk and builds trust in the results |

## What I did, step by step

### 1. Cleaned and prepared the data
**I used** Python and pandas **to** prepare IBM's HR dataset of 1,470 employees, with details like age, income, job role, overtime and years at the company. **The impact:** a clean, consistent dataset the model can learn from. Missing values are filled in automatically, so the tool won't break on incomplete records.

### 2. Added "workplace connection" information
**I used** NetworkX (a tool for mapping relationships) **to** connect employees who share the same department, job role or overtime status, creating a network of 1,470 people and 870,921 connections. From that network I measured two things for each person: how many coworkers they're linked to, and how tight-knit their group is. **The impact:** the model can see each employee in the context of their workplace, not just as an isolated row in a spreadsheet. Both measures show up among the top factors in the example explanation below.

### 3. Built the prediction model
**I used** scikit-learn's random forest (a model that combines hundreds of decision trees, each voting on the answer) **to** predict whether each employee will leave. I trained it on 80% of the employees and tested it on the other 20%, which it had never seen. Because only about 1 in 6 employees leave, I told the model to pay extra attention to those cases. **The impact:** the model was right **84.7%** of the time, beating the 80% goal I set at the start.

### 4. Explained every prediction in plain English
**I used** SHAP (a method that breaks a prediction down factor by factor) **to** show exactly what pushed each person's risk up or down. **The impact:** HR gets a reason, not just a number. For example, employee #151 started at an average risk of about 50% and ended at just **8.5%**: their short commute, income and age lowered the risk, while having only 1 year at the company raised it.

![How each factor changed employee 151's risk](images/shap_waterfall_employee_151.png)

**How to read this chart:** read it from the bottom up. Every employee starts at the same baseline, about 50% (bottom right). Each bar is one fact about this employee: **blue bars lower** the chance they'll quit and **red bars raise** it, and the number shows by how much. After all the facts are added up, this employee lands at **8.5%** (top), so they're unlikely to leave.

- **Lowering the risk:** they live close to work, their income level, they're connected to many coworkers in similar roles, and their age (34).
- **Raising the risk:** they've only been at the company 1 year, and newer employees are more likely to leave.

The tool also writes out the top five reasons as a short list:

![Top reasons in plain English](images/top_reasons_employee_151.png)

**In everyday words:** the model thinks employee #151 will probably stay. Living close to work, their pay level, strong connections at work and their age all point toward staying. The one warning sign is that they're new. For HR, the takeaway might be: low risk overall, but check in on how their first year is going.

### 5. Turned it into a real app
**I used** Flask (to build a web page and a data connection other systems can call) and Docker (to package everything so it runs the same on any computer) **to** turn the model into a working tool. **The impact:** someone with no coding skills can type in an employee's details and get a prediction in under one second, and IT can install it on any machine with one command.

| The app running in Docker | The web form HR would use |
|---|---|
| ![Docker](images/docker_container_running.png) | ![Web form](images/app_form_prediction.png) |

## Results

![Model results](images/model_results.png)

Out of 294 test employees:

| What I measured | Result | What it means in plain terms |
|---|---|---|
| Accuracy | **84.7%** | The model got about 85 out of every 100 predictions right |
| Recall (Stayed, class 0) | 96% identified | It almost always recognizes someone who's staying |
| Precision (Left, class 1) | right 55% of the time | About half of its warnings are correct |
| Recall (Left, class 1) | 12 of 47 caught (26%) | It misses most people who actually quit |

**Being honest about the weak spot:** because so few employees leave, the model plays it safe and usually predicts "stays." It's very reliable at confirming who's staying, but it catches only about 1 in 4 people who actually quit. Catching more of them is the top priority for the next version.

## What I'd do next
- **Catch more people who quit:** rebalance the data so the model learns more from employees who left.
- **Keep it current:** retrain the model regularly as new employee data comes in.
- **Show explanations in the app:** adding the plain-English reasons to the web form would let HR see them instantly. Each prediction would come with its SHAP explanation, showing what raised or lowered that employee's risk. I'd also redesign the form for HR users, with dropdown menus, clear labels and a simple low, medium or high risk result.
- **Ask HR only for what they know:** I'd remove the graph degree and graph clustering boxes and have the app calculate both automatically from department, job role and overtime.
- **Test on real data:** IBM made this dataset up for teaching, so the model should be tested on real company data before anyone relies on it.

### My plan to optimize the model
I'd use a **hill-climbing** approach: change one thing at a time, keep it only if the scores improve, and repeat until they level off.

1. **Set the target:** raise recall on employees who leave first (26% today), because a missed leaver is the costliest mistake. Set minimum levels for precision (55% today) and accuracy (84.7% today) so the gains don't come from flagging everyone.
2. **Measure fairly:** score every change with 5-fold cross-validation on the training data, and save the test set for one final check.
3. **Climb one step at a time:** try rebalancing methods such as SMOTE, then tune the forest's settings (tree depth, leaf size, number of trees), then adjust the risk cutoff that triggers a warning, then compare against XGBoost.
4. **Avoid false peaks:** repeat the search from several starting points, so it doesn't settle for the first decent result.
5. **Report the outcome:** compare recall, precision and accuracy before and after, and explain what each change means for HR.

## Using it responsibly
- **Gender is excluded** from the model to reduce bias.
- The tool is meant to **support** retention conversations, never to make decisions automatically or to penalize anyone.
- Every prediction can be explained, so results can be checked and questioned.
- Real HR data should be protected and seen only by authorized people.



---

## For technical reviewers

<details>
<summary>How it's built (click to expand)</summary>

```
IBM HR data (1,470 employees)
   │
   ├─► Graph features (NetworkX): employees = nodes; shared department / job role / overtime = edges
   │      1,470 nodes, 870,921 edges → degree + clustering coefficient per employee
   │
   ├─► scikit-learn Pipeline
   │      ColumnTransformer: median imputation (numeric) | most-frequent imputation + one-hot (categorical)
   │      RandomForestClassifier(n_estimators=200, class_weight="balanced")
   │      80/20 stratified train/test split, gender excluded
   │
   ├─► SHAP TreeExplainer → per-employee explanations + plain-English reasons
   │
   └─► joblib → Flask app (GET / health check, POST /predict JSON API, /form web page) → Docker container
```

**Classification report (test set, n=294):** class 0 precision 0.87 / recall 0.96; class 1 precision 0.55 / recall 0.26; confusion matrix [[237, 10], [35, 12]].

**API example:** `POST /predict` with the employee's fields returns `{"attrition_prediction": 0 or 1, "probability": 0-1}`, or an error if fields are missing.
</details>

<details>
<summary>Run it yourself (click to expand)</summary>

1. Download `WA_Fn-UseC_-HR-Employee-Attrition.csv` from [Kaggle: IBM HR Analytics Employee Attrition & Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) and save it in the `data/` folder.
2. Run the notebook:
   ```bash
   pip install -r requirements.txt
   jupyter notebook notebooks/employee_attrition_model.ipynb
   ```
3. Build and run the app:
   ```bash
   cd app
   docker build -t attrition-app .
   docker run -p 5000:5000 attrition-app
   ```
   Then open http://localhost:5000/form

Notes: results were reproduced exactly with scikit-learn 1.8.0, and other versions may differ slightly. The notebook keeps the outputs from the original run. Cells 8-10 use two variables (`X_employee_dense`, `sv_employee`) from a cell that was later removed, so those cells raise an error if the notebook is rerun from the top.
</details>

<details>
<summary>What's in this repository (click to expand)</summary>

```
├── notebooks/employee_attrition_model.ipynb   # full analysis with outputs
├── app/
│   ├── app.py                # Flask API + web form
│   ├── Dockerfile
│   ├── requirements.txt
│   └── attrition_model.pkl   # trained model
├── images/                   # charts and screenshots used above
├── docs/
│   └── MSBA_307_Final_Paper.pdf   # full project paper
├── data/README.md            # where to get the dataset
└── requirements.txt
```
</details>

## About the data
**[IBM HR Analytics Employee Attrition & Performance (view on Kaggle)](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)**

A fictional dataset created by IBM data scientists for teaching. It isn't included in this repository, so use the link above to view or download it.

## Contact
**John Sorensen**

- M.S. Business Analytics (ML minor), Golden Gate University
- B.S. Finance, San Jose State University

[LinkedIn](https://www.linkedin.com/in/johnsorensen23) · [Email](mailto:brookjohn157@gmail.com)
