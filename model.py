import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

dataset = pd.read_csv('vehicle_maintenance_dataset.csv')


# print(dataset.duplicated().sum())
# print(dataset.isnull().sum())

dataset_clean = dataset.drop_duplicates()

# print(round(dataset_clean['Average_Daily_Distance_KM'].mean(), 1))
# print(round(dataset_clean['Last_Service_Days_Ago'].mean(), 1))
# print(round(dataset_clean['Engine_Temperature_C'].median(), 1))
# print(round(dataset_clean['Engine_Vibration_Level'].mean(), 1))
# print(round(dataset_clean['Battery_Voltage'].mean(), 1))
# print(round(dataset_clean['Oil_Pressure'].mean(), 1))
# print(round(dataset_clean['Brake_Wear_Percentage'].mean(), 1))
# print(round(dataset_clean['Tire_Pressure_PSI'].mean(), 1))

dataset_clean['Average_Daily_Distance_KM'] = dataset_clean['Average_Daily_Distance_KM'].fillna(115.9)
dataset_clean['Last_Service_Days_Ago'] = dataset_clean['Last_Service_Days_Ago'].fillna(188.0)
dataset_clean['Engine_Temperature_C'] = dataset_clean['Engine_Temperature_C'].fillna(92.6)
dataset_clean['Engine_Vibration_Level'] = dataset_clean['Engine_Vibration_Level'].fillna(0.5)
dataset_clean['Battery_Voltage'] = dataset_clean['Battery_Voltage'].fillna(12.5)
dataset_clean['Oil_Pressure'] = dataset_clean['Oil_Pressure'].fillna(39.9)
dataset_clean['Brake_Wear_Percentage'] = dataset_clean['Brake_Wear_Percentage'].fillna(60.1)
dataset_clean['Tire_Pressure_PSI'] = dataset_clean['Tire_Pressure_PSI'].fillna(56.8)

# print(dataset_clean.isnull().sum())

X = dataset_clean.drop(columns=['Vehicle_ID' ,"Manufacturer_Category",'Maintenance_Required'])
y = dataset_clean['Maintenance_Required']


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=40
)
# print(len(X_train))

categorical_columns = [
    "Vehicle_Type",
    # "Manufacturer_Category",
    "Fuel_Type"
]

preprocessor = ColumnTransformer (
    transformers=[
        ("Categorical",OneHotEncoder(handle_unknown="ignore"),categorical_columns)
    ],
    remainder="passthrough"
)

model = Pipeline(steps= [
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=600,
        random_state=50
    ))
])

model.fit(X_train,y_train)

y_pred = model.predict(X_test)

result = pd.DataFrame({
    "Actual Values": y_test.values,
    "Predicted values": y_pred
})
print(result.head(20))


print("Accuracy Score: ", round(accuracy_score(y_test,y_pred), 2) * 100, "%")


