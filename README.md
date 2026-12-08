# Applied AI Solutions for Business and Technology<br>

### Rachana Sripathi<br>

> *From "what is a training set?" to a working spam detector: my seven-project journey through applied machine learning.*<br>

**Course:** Applied AI Solutions for Business and Technology<br>
**Stack:** Python - scikit-learn - TensorFlow / Keras - Google Colab<br>
**Portfolio:** 7 projects - 5 datasets - 1 end-to-end pipeline, 1 neural network, 1 NLP classifier<br>

---

## Quick Navigation<br>

* [The Big Picture](#the-big-picture)<br>
* [Projects Completed](#projects-completed)<br>
* [Project Cards](#project-cards)<br>
* [My Metrics Cheat Sheet](#my-metrics-cheat-sheet)<br>
* [Reflection](#reflection)<br>
* [What I Would Do Next](#what-i-would-do-next)<br>
* [AI Statement](#ai-statement)<br>
* [Link to the Project Notebooks](#link-to-the-project-notebooks)<br>

---

## The Big Picture

This course followed a deliberate arc, and each project built on the one before it:<br>

```
Module 1  ->  how a full ML project flows (data -> pipeline -> model -> tuning -> test)
Module 2  ->  how to judge a classifier honestly (beyond accuracy)
Module 3  ->  SVMs: margins, kernels and why scaling is not optional
Module 4  ->  Decision Trees and the "wisdom of the crowd" behind Random Forests
Module 5  ->  Dimensionality reduction: PCA, t-SNE and friends
Module 6  ->  Neural networks with Keras, learning-rate search and callbacks
Module 7  ->  Natural language processing: turning text into numbers
```

By the end I could take raw data, whether tabular, image or text, prepare it, train several kinds of models, evaluate them with the right metrics, and explain the results in plain English.<br>

---

## Projects Completed

Projects completed in this course:<br>

* Project 1 Chapter 1: Machine Learning Review<br>
* Project 2 Chapter 3: Classification<br>
* Project 3 Chapter 5: Support Vector Machines<br>
* Project 4 Chapter 6: Decision Trees<br>
* Project 5 Chapter 8: Dimensionality Reduction<br>
* Project 6 Chapter 10: Artificial Neural Networks<br>
* Project 7 Chapter 16: Natural Language Processing<br>

---

## Project Cards

### Project 1 - Machine Learning Review<br>

| | |
|---|---|
| **The question** | Can we predict a California district's median house value from census data? |
| **Data** | California Housing, 20,640 districts, 9 numeric features and 1 categorical (`ocean_proximity`) |
| **What I built** | A full pipeline: stratified split on income bands, median imputation, one-hot encoding, scaling, ratio features, K-Means "cluster similarity" location features, all inside a `ColumnTransformer` |
| **Models** | Linear Regression, Decision Tree, Random Forest, SVR, with GridSearchCV and RandomizedSearchCV tuning |
| **Result** | Final Random Forest test RMSE of about **41,556** (95% confidence interval roughly 39,600 - 43,800). Model saved with `joblib` |

**Lesson:** The Decision Tree had a training error of exactly 0, yet its cross-validated RMSE was about 66,400 while the Random Forest's was about 46,900. A perfect training score only tells you the model memorized the data.<br>

### Project 2 - Classification<br>

| | |
|---|---|
| **The question** | How good is a "5 detector" really, and how do we measure that fairly? |
| **Data** | MNIST, 70,000 handwritten digits (60,000 train / 10,000 test) |
| **What I built** | `SGDClassifier` binary classifiers for the digit 5 and then the digit 3, evaluated with cross-validation, confusion matrices, precision, recall, F1 and ROC curves; a Random Forest comparison for the 5 detector |
| **Result (digit 5)** | Accuracy about 95 - 96%, precision 0.837, recall 0.651, F1 0.733, ROC-AUC 0.960 |
| **Result (digit 3)** | Precision 0.911, recall 0.655, F1 0.762, ROC-AUC about 0.960 |
| **Random Forest (digit 5)** | Precision 0.990, recall 0.873, F1 0.927, ROC-AUC 0.998 |

**Lesson:** A `DummyClassifier` that never says "5" is already about 91% accurate. Accuracy on imbalanced data is a trap. Raising the threshold to reach 90% precision cut recall to about 48%, which made the precision/recall trade-off very concrete.<br>

### Project 3 - Support Vector Machines<br>

| | |
|---|---|
| **The question** | Can chemical measurements identify which of three cultivators produced a wine? |
| **Data** | Wine dataset, 178 samples, 13 features, 3 classes |
| **What I built** | `LinearSVC` and `SVC` (RBF) inside scaling pipelines, tuned with `RandomizedSearchCV` over `C` and `gamma`, plus an actual-vs-predicted plot for the first 20 test samples |
| **Result** | Unscaled LinearSVC: 91.0% (and it would not converge). Scaled LinearSVC: 97.7%. Tuned RBF SVM: 99.3% CV and **97.8% on the test set** |

**Lesson:** The convergence warning was a hint, not a bug to brute-force. Even with 1,000,000 iterations the unscaled model failed, because features like Proline (values in the thousands) drowned out features like Nonflavanoid Phenols (values below 1).<br>

### Project 4 - Decision Trees<br>

| | |
|---|---|
| **The question** | How much better is a crowd of trees than one tree? |
| **Data** | Synthetic "moons" dataset, 10,000 points with noise = 0.4 |
| **What I built** | A grid-searched tree (best `max_depth=6`, `max_leaf_nodes=17`), then a hand-made forest: 1,000 trees, each trained on only 100 samples, combined by majority vote |
| **Result** | Single tuned tree **85.95%**; the average weak tree about 80.6%; majority vote **87.3%** |

**Lesson:** Individually weak, slightly different models can beat a carefully tuned single model once they vote together. That is the core idea of a Random Forest, and I built it myself to see it work.<br>

### Project 5 - Dimensionality Reduction<br>

| | |
|---|---|
| **The question** | Does shrinking 784 pixel features down with PCA always help? |
| **Data** | MNIST (full set for PCA experiments, 5,000-image subset for visualization) |
| **PCA + Random Forest** | Slower (1 min 14 s to 3 min 36 s) and less accurate (97.05% to 94.88%) |
| **PCA + SGDClassifier** | Faster (4 min 2 s to 43.5 s, about 5.5x) and slightly more accurate (87.4% to 89.59%) |
| **Visualization race** | t-SNE (about 1 min) gave clear digit clusters; PCA (0.3 s), LLE (4.6 s) and LDA (1.6 s) were fast but overlapped; MDS took about 14 minutes with no benefit |

**Lesson:** Dimensionality reduction is a hypothesis to test, not a free upgrade. The same PCA that hurt one model helped another.<br>

### Project 6 - Artificial Neural Networks<br>

| | |
|---|---|
| **The question** | Can a deep MLP learn MNIST well when training is managed properly? |
| **Data** | MNIST via Keras (55,000 train / 5,000 validation / 10,000 test, pixels scaled to 0 - 1) |
| **What I built** | A `Sequential` network, 784 - 300 (ReLU) - 100 (ReLU) - 10 (softmax), with an exponential learning-rate sweep, `EarlyStopping`, `ModelCheckpoint` and `TensorBoard` |
| **Learning rate** | Loss exploded above about 0.6, so I trained at 0.3 |
| **Result** | Training ran for 25 epochs, and the best saved model scored **97.52% test accuracy** (loss about 0.086) |

**Lesson:** Choosing a learning rate by plotting loss against rate is far better than guessing. Checkpointing also meant I kept the best model instead of the last one.<br>

### Project 7 - Natural Language Processing<br>

| | |
|---|---|
| **The question** | Can a neural network tell spam SMS messages from legitimate ones? |
| **Data** | UCI SMS Spam, 5,574 messages (stratified 75/25 split: 4,180 train / 1,394 test) |
| **What I built** | Class-balance and message-length exploration, text cleaning (lowercase, strip punctuation and digits, remove stopwords), Bag-of-Words with 3,000 features, then a 64 - 32 - 1 network with dropout, Adam and binary cross-entropy |
| **Result** | **98.71% test accuracy**; spam precision 0.99, recall 0.91, F1 0.95 |
| **Extras** | A Graphviz pipeline diagram and an interactive widget where you can type a message and get a ham/spam verdict |

**Lesson:** Spam recall (0.91) is lower than ham recall (1.00). Overall accuracy hides that, and it would be the first thing to improve in a real filter.<br>

---

## My Metrics Cheat Sheet

A note-to-self I would reuse on any future project:<br>

| Situation | What I now reach for |
|-----------|----------------------|
| Classes are imbalanced | Precision, recall, F1, confusion matrix, not accuracy |
| Missing a positive is costly (fraud, disease) | Prioritize recall, lower the threshold |
| False alarms are costly (spam filters blocking real mail) | Prioritize precision, raise the threshold |
| Comparing models independent of threshold | ROC-AUC (or the precision/recall curve) |
| Regression | RMSE, with a bootstrap confidence interval on the test set |
| Model looks "too good" | Compare training score with cross-validation score |
| Features have very different scales | Scale them (SVMs, SGD and neural networks all care) |
| Many features and slow training | Test PCA, and measure both speed and accuracy |

---

## Reflection

### What I learned across all modules<br>

The biggest shift for me was moving from "does the code run?" to "can I trust this number?" Project 1 taught me that the model is only one step in a long workflow, and that careless splitting or imputation can quietly ruin everything after it.<br>
Projects 2 and 3 taught me to read results critically: a 95% accuracy that came from a lopsided dataset, and a convergence warning that was really a feature-scaling problem.<br>
Project 4 showed me why ensembles work, and Project 5 showed me that clever techniques like PCA are not guaranteed to help, so they must be tested for each model.<br>
Projects 6 and 7 let me work with neural networks, first on images and then on text, and I learned how learning rates, early stopping and dropout keep training under control.<br>

### Skills I developed<br>

* **Data preprocessing:** stratified sampling, imputation, one-hot encoding, scaling, feature engineering, text cleaning, stopword removal and Bag-of-Words.<br>
* **Model tuning:** `GridSearchCV`, `RandomizedSearchCV`, cross-validation, learning-rate search, dropout and early stopping.<br>
* **Evaluation:** confusion matrices, precision/recall/F1, ROC-AUC, RMSE with confidence intervals, and train-versus-validation comparisons.<br>
* **Visualization:** decision boundaries, ROC and precision/recall curves, t-SNE scatterplots, training curves, TensorBoard, Graphviz diagrams and an interactive widget.<br>
* **Tools:** pandas, NumPy, scikit-learn, TensorFlow/Keras, NLTK, Matplotlib, Seaborn and Google Colab.<br>
* **Communication:** explaining each result in plain language and connecting it to a business use case such as credit risk, churn, fraud or spam filtering.<br>

### How these projects prepare me for real-world ML tasks<br>

In a real job, nobody hands over a clean dataset and a metric. These projects gave me practice at the parts that matter: building reproducible pipelines, choosing evaluation metrics that match business risk, tuning without fooling myself, saving a trained model, and checking whether a more complex technique is actually worth its cost.<br>
The business examples I wrote about, such as loan-approval trees, churn prevention, predictive maintenance, demand forecasting and spam filtering, are exactly the kinds of problems companies solve with these tools.<br>
I now feel ready to take a messy dataset from first look to a tested, explainable model and to defend my choices along the way.<br>

---

## What I Would Do Next

Each project left me with an idea I want to try:<br>

* Re-run the housing pipeline with gradient boosting and compare it with the Random Forest.<br>
* For MNIST, try a convolutional neural network and see how far it beats the dense network's 97.5%.<br>
* For the spam filter, tune the decision threshold and add TF-IDF or n-gram features to raise spam recall.<br>
* Use Keras Tuner on Project 6, which the notebook marks as a TODO, instead of manual tuning.<br>

---

## AI Statement

I used **Google Gemini** as a study partner and coding helper across these projects, but the analysis and conclusions in my notebooks are my own.<br>
In the classification project, Gemini generated the code for the digit-3 classifier (the `SGDClassifier`, cross-validation, confusion matrix and the precision, recall, F1 and ROC-AUC calculations), which let me spend my time interpreting the metrics.<br>
In the SVM project it explained ideas such as feature scaling and the kernel trick in plain English, and in the decision tree project it helped with Python and visualization code, runtime formatting issues and structuring my explanations.<br>
In the dimensionality reduction project, I used it to understand the code, to troubleshoot why the Random Forest ran slower on PCA-reduced data, and to interpret timing comparisons such as MDS against PCA.<br>
In the neural network project it helped me debug errors and produce the network visualization and the TensorBoard fix, and in the NLP project it sped up visualization steps and suggested approaches for tokenizing and preprocessing text.<br>
Every suggestion was run in my own notebook, checked against the course material, and rewritten in my own words where I wrote explanations.<br>

---

## Link to the Project Notebooks

All seven notebooks are in one public Google Drive folder (anyone with the link can view):<br>

* [Link to Project on Google](https://drive.google.com/drive/folders/1Bf0TfSry9eKDO1pj-qc8LBUihKPKi4lA?usp=sharing)<br>

---

**Rachana Sripathi**<br>
*Applied AI Solutions for Business and Technology*<br>
