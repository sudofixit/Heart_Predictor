# Patients.py
import pandas as pd

class Patient:
    """Represents a patient with validated attributes."""

    def __init__(self, age, sex, cp, trestbps, chol, fbs, restecg,
                 thalach, exang, oldpeak, slope, ca, thal):
        try:
            self.age = int(age)
            assert 1 <= self.age <= 120, "Age must be between 1 and 120."

            self.sex = int(sex)
            assert self.sex in [0, 1], "Sex must be 0 or 1."

            self.cp = int(cp)
            assert self.cp in [0, 1, 2, 3], "Chest Pain Type must be 0-3."

            self.trestbps = int(trestbps)
            assert 50 <= self.trestbps <= 250, "Resting Blood Pressure unrealistic."

            self.chol = int(chol)
            assert 50 <= self.chol <= 600, "Cholesterol level unrealistic."

            self.fbs = int(fbs)
            assert self.fbs in [0, 1], "Fasting Blood Sugar must be 0 or 1."

            self.restecg = int(restecg)
            assert self.restecg in [0, 1, 2], "Resting ECG must be 0-2."

            self.thalach = int(thalach)
            assert 50 <= self.thalach <= 250, "Max Heart Rate unrealistic."

            self.exang = int(exang)
            assert self.exang in [0, 1], "Exercise-Induced Angina must be 0 or 1."

            self.oldpeak = float(oldpeak)
            assert 0 <= self.oldpeak <= 10, "Oldpeak unrealistic."

            self.slope = int(slope)
            assert self.slope in [0, 1, 2], "Slope must be 0-2."

            self.ca = int(ca)
            assert 0 <= self.ca <= 4, "Number of Major Vessels must be 0-4."

            self.thal = int(thal)
            assert self.thal in [0, 1, 2, 3], "Thalassemia must be 0-3."

        except AssertionError as ae:
            raise ValueError(f"Validation error: {ae}")
        except ValueError as ve:
            raise ValueError(f"Type error: {ve}")

    def to_dataframe(self):
        return pd.DataFrame({
            'age': [self.age],
            'sex': [self.sex],
            'cp': [self.cp],
            'trestbps': [self.trestbps],
            'chol': [self.chol],
            'fbs': [self.fbs],
            'restecg': [self.restecg],
            'thalach': [self.thalach],
            'exang': [self.exang],
            'oldpeak': [self.oldpeak],
            'slope': [self.slope],
            'ca': [self.ca],
            'thal': [self.thal]
        })
