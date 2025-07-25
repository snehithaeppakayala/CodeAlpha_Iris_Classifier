#  Iris Flower Classification – Decision Tree with Web App
This project predicts the species of an Iris flower using four input features: **sepal length**, **sepal width**, **petal length**, and **petal width**. It uses a **Decision Tree Classifier** and provides a clean **Flask web interface** for real-time predictions.

##  Project Highlights
-  Built using the classic **Iris dataset**
-  Trained a **Decision Tree Classifier**
-  Visualized with:
  - Pairplot
  - Bar chart and Pie chart
  - Decision tree diagram
-  Evaluated model using classification report & accuracy score
-  Model saved using `pickle`
-  Developed a **Flask web app** with a clean HTML UI for predictions

##  Project Structure
iris-classifier/
│
├── iris_classification.py  # Main ML script with training + visualizations
├── iris_model.pkl  # Pickled trained model
├── app.py  # Flask web server
├── templates/
│ └── index.html  # Web UI form
├── requirements.txt  # Python dependencies
└── README.md  # You're reading it!

##  Technologies Used

- Python
- Pandas
- Numpy
- Scikit-learn
- Matplotlib & Seaborn
- Flask
- Pickle (for model saving)
- HTML/CSS (for frontend)

##  Visualization
- Bar and Pie charts for species distribution
![alt text](<Screenshot 2025-07-26 030339-1.png>)

- Pairplot for feature correlation
![alt text](<Screenshot 2025-07-26 030414.png>)

- Decision Tree structure for model interpretation
![alt text](<Screenshot 2025-07-26 030519.png>)

- Web UI form for prediction
![alt text](<Screenshot 2025-07-26 031026.png>)

How to Run the Project

### 1. Clone the Repository
git clone https://github.com/snehithaeppakayala/iris-classifier-web.git
cd iris-classifier-web

###2. Install Dependencies
pip install -r requirements.txt

####3. Run the Flask App
python app.py

###4. Open in Browser
http://localhost:5000
Enter values for Sepal & Petal dimensions → click "Predict" → get predicted Iris species!

What I Learned
Building end-to-end machine learning pipelines
Training and evaluating classification models
Visualizing decision trees and feature relationships
Saving/loading models with Pickle
Creating a basic Flask web app for ML deployment
Frontend integration with HTML and Flask

Author
Eppakayala Snehitha
https://github.com/snehithaeppakayala

