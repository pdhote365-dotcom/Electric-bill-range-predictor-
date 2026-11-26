# ⚡ VoltSense AI — Electricity Bill Range Predictor

An interactive, client-side web application and machine learning classification dashboard that predicts whether a household's upcoming electricity bill will fall into the **Low**, **Medium**, or **High** range to promote proactive energy awareness[cite: 1, 3, 4].

---

## 📌 Problem Statement
Households often face unexpected electricity bill spikes at the end of a billing cycle because residential tariffs scale non-linearly across consumption slabs[cite: 1, 4]. **VoltSense AI** provides an early classification of the upcoming bill range using historical consumption, daily appliance usage, and household occupancy so users can adjust high-load appliances before crossing into expensive tariff tiers[cite: 1, 4].

---

## ✨ Key Features
* **Multi-Class Softmax Classifier (In-Browser ML):** Trains a Multinomial Logistic Regression model directly in JavaScript via batch gradient descent with Z-score standardization—requiring zero backend servers or external APIs[cite: 3, 4].
* **Interactive Prediction Dashboard:**
  * Adjust **Previous Month Units (kWh)**, **Number of Occupants**, **Billing Season**, and **Currency Tariff Slabs (`₹ INR` / `$ USD`)** in real time[cite: 4].
  * Configure daily runtime hours across an **8-appliance load matrix** (Air Conditioner, Refrigerator, Geyser, Washing Machine, TV, Workstation, Lighting/Fans, Induction/Microwave)[cite: 3, 4].
  * View live predictions via an animated **SVG Confidence Gauge**, **Softmax Probability Bars**, **Appliance Load Donut Chart**, and a **6-Month Consumption Trajectory Chart**[cite: 3, 4].
  * Save test runs to a **Prediction History Log** and export results to **CSV**[cite: 3, 4].
* **What-If Eco Optimizer:** Compares the current household schedule against an auto-optimized schedule (trimming peak high-wattage appliance runtimes) to demonstrate monthly kWh savings and tariff bracket shifts[cite: 3, 4].
* **ML Model Lab:** Tune hyperparameters (`learning rate` and `epochs`), inspect the live **Cross-Entropy Loss Curve** and **Feature Importance**, and add new labeled household records to retrain the model on the fly[cite: 3, 4].

---

## 🧠 Machine Learning Methodology

### 1. Input & Engineered Features
1. **Previous Units ($x_1$):** Baseline electricity consumption (kWh) from the prior billing cycle[cite: 1, 4].
2. **Appliance Usage Load ($x_2$):** Monthly consumption derived from $\sum (\text{Wattage} \times \text{Daily Hours} \times 30 \times \text{Seasonal Factor}) / 1000$[cite: 1, 4].
3. **Number of Occupants ($x_3$):** Total residents in the household[cite: 1, 4].
4. **Per-Capita Load Ratio ($x_4$):** Engineered interaction feature calculated as $(0.45x_1 + 0.55x_2) / \max(1, x_3)$ to capture per-person consumption intensity[cite: 4].

### 2. Target Classes
* **Low:** Projected consumption $< 250\text{ kWh}$[cite: 1, 4]
* **Medium:** Projected consumption $250\text{ kWh} - 520\text{ kWh}$[cite: 1, 4]
* **High:** Projected consumption $> 520\text{ kWh}$[cite: 1, 4]

### 3. Model Equation
Features are standardized ($z = \frac{x - \mu}{\sigma}$) and passed through a Softmax layer trained to minimize categorical cross-entropy loss across 75 household consumption profiles[cite: 4]:
$$P(y = k \mid \mathbf{z}) = \frac{e^{\mathbf{w}_k^T \mathbf{z} + b_k}}{\sum_{j=1}^{3} e^{\mathbf{w}_j^T \mathbf{z} + b_j}}$$

---

## 🛠️ Tech Stack
* **Frontend:** HTML5, CSS3 (Responsive Dark UI Grid & Flexbox)
* **Logic & ML Engine:** Vanilla JavaScript (ES6+)
* **Data Visualization:** Native HTML5 `<canvas>` & Inline `<svg>`

---

## 🚀 How to Run
1. Download or extract the project folder (`electricity-bill-range-predictor.zip`)[cite: 2].
2. Double-click `index.html` to open it in any modern web browser (Chrome, Edge, Firefox, Safari)[cite: 3].
3. Use the **Quick Household Scenarios** bar at the top (`1BHK Bachelor`, `3BHK Family`, `Large Villa Summer`) to test different predictions immediately[cite: 4].

---

## 📂 Project Structure
```text
electricity-bill-range-predictor/
├── index.html      # Complete web application (UI, styles, charts & Softmax ML engine)
└── README.md       # Project documentation and usage guide
