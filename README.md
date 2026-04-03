# 🏦 LoanLens — Loan Approval Prediction

A machine learning project that simulates an intelligent loan approval system for a mid-sized financial institution. The system predicts whether a loan application should be **Approved or Rejected** based on applicant demographics, financial profile, and credit history — reducing manual bias and improving decision speed.

---

## 📌 Problem Statement

**SecureTrust Bank** processes hundreds of loan applications daily across urban and rural regions of India. Their manual verification process is slow, inconsistent, and prone to two critical failures:

- **False Rejections** — creditworthy customers get rejected, causing business loss
- **False Approvals** — high-risk customers get approved, causing financial loss

This project builds a classification model to automate initial screening and flag applications before final human review.

---

## 📂 Dataset

A structured loan application dataset containing **1,000 applicant records** with **20 raw features** (31 after encoding) covering:

- **Personal Info** — Age, Gender, Marital Status, Dependents, Education Level
- **Financial Profile** — Applicant Income, Co-applicant Income, Savings, Collateral Value, Existing Loans
- **Credit Info** — Credit Score, DTI Ratio, Loan Amount, Loan Term, Loan Purpose
- **Employment** — Employment Status, Employer Category, Property Area

**Target Variable:** `Loan_Approved` (1 = Approved, 0 = Rejected)

---

## 🔄 Workflow

```
Data Loading → EDA → Missing Value Imputation → Feature Encoding
→ Correlation Analysis → Train-Test Split → Feature Scaling
→ Model Training → Evaluation → Feature Engineering → Re-evaluation
```

**Key preprocessing steps:**
- Mean imputation for numerical columns, mode imputation for categorical
- Label Encoding for ordinal features (`Education_Level`, `Loan_Approved`)
- One-Hot Encoding (drop-first) for nominal features
- StandardScaler applied on train set only to prevent data leakage

**Feature Engineering (Section 6):**
- `DTI_Ratio²` and `Credit_Score²` — capture non-linear relationships
- `log(Applicant_Income)` — reduces right skew in income distribution

---

## 📊 Model Results

### Before Feature Engineering

| Model | Precision | Recall | F1 Score | Accuracy |
|---|---|---|---|---|
| Logistic Regression | 0.783 | 0.770 | 0.777 | 86.5% |
| KNN (k=7) | 0.783 | 0.770 | 0.777 | 86.5% |
| **Naive Bayes** | **0.804** | 0.738 | 0.769 | **86.5%** |

### After Feature Engineering

| Model | Precision | Recall | F1 Score | Accuracy |
|---|---|---|---|---|
| **Logistic Regression** ✅ | 0.785 | **0.836** | **0.810** | **88.0%** |
| KNN (k=7) | 0.646 | 0.508 | 0.569 | 76.5% |
| Naive Bayes | 0.811 | 0.705 | 0.754 | 86.0% |

> **Precision is the primary metric** — false approvals (Type I errors) carry higher financial risk than false rejections in a lending context.

**Final Model: Logistic Regression (post feature engineering)**
- Best F1 Score: **0.810**
- Best Recall: **0.836** — catches the most actual approvals correctly
- Accuracy improved from 86.5% → **88.0%** after feature engineering

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3 |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Environment | Jupyter Notebook |

---

## 🚀 How to Run

1. Clone the repository
```bash
git clone https://github.com/Srixjan/LoanLens.git
cd LoanLens
```

2. Install dependencies
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

3. Open the notebook
```bash
jupyter notebook LoanLens.ipynb
```

> Make sure `loan_approval_data.csv` is in the same directory as the notebook.

---

## 📁 Repository Structure

```
LoanLens/
│
├── LoanLens.ipynb          # Main notebook
├── loan_approval_data.csv  # Dataset
└── README.md               # Project documentation
```

---

## 🔍 Key Findings

- Credit Score > 650 is the strongest individual predictor of loan approval
- Feature engineering improved Logistic Regression F1 by ~3.3% and recall by ~6.5%
- KNN degraded significantly after feature engineering — sensitive to the expanded feature space
- Naive Bayes maintained high precision but lower recall — conservative approver

---

*Built as part of a machine learning portfolio project.*