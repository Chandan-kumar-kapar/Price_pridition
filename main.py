import streamlit as st
import pandas as pd
import joblib
import time
from PIL import Image
import os
import pickle
import random
import numpy as np
import configparser
import requests
from io import BytesIO

# Read the configuration file
config = configparser.ConfigParser()
config.read("config.ini")


directory = os.path.join(os.getcwd(), "model")


##### ----------------------------------- Model 1 start -----------------------------######
# Load Model Model_1
model_1_coverage_file = 'coverage_model 3.pkl'
model_1_coverage = joblib.load(model_1_coverage_file)

model_1_premium_file = 'premium_model 3.pkl'
model_1_premium = joblib.load(model_1_premium_file)

# Load feature names for model_1
feature_names_file = 'feature_names1.txt'
with open(feature_names_file, 'r') as f:
    input_feature_model_1 = f.read().splitlines()

# Load encoding  for model_1
model_1_encoder_file = 'encoding_info 3.pkl'
with open(model_1_encoder_file, "rb") as f:
    model_1_encoder = pickle.load(f)


def model_1_preprocess_inputs(inputs):
    df = pd.DataFrame(inputs, index=[0])

    temp = df.to_dict(orient="records")

    # Preprocess input column names dynamically
    df.columns = [col.replace(' ', '_') + '_' + str(val)
                  if not str(val).isdigit() else col
                  for col, val in temp[0].items()]

    for col in model_1_encoder:
        if col not in df.columns:
            df[col] = 0
        else:
            if not str(df[col][0]).isdigit():
                df[col] = 1
    columns_to_drop = list(set(df.columns) - set(model_1_encoder))
    df.drop(columns=columns_to_drop, inplace=True)
    df = df[model_1_encoder]
    return df


def model_1_predict_premium(inputs):
    inputs_processed = model_1_preprocess_inputs(inputs)
    print(inputs_processed.to_dict(orient='records'), 1111111)
    return model_1_premium.predict(inputs_processed)


def model_1_predict_coverage(inputs):
    inputs_processed = model_1_preprocess_inputs(inputs)
    print(inputs_processed.to_dict(orient='records'))
    return model_1_coverage.predict(inputs_processed)

##### ----------------------------------- Model 1 End -----------------------------######


### -----------------------------------Model 2 Start ------------------------------------------------------####
# Load Model Model_2
model_2_file = 'model.pkl'
model_2 = joblib.load(model_2_file)


# Load feature names for model_2
feature_names_file = 'feature_names2.txt'
with open(feature_names_file, 'r') as f:
    input_feature_model_2 = f.read().splitlines()


# Load encoding  for model_2
model_2_marital_encoder_file = 'label_encoder_marital.pkl'
model_2_marital_encoder = joblib.load(model_2_marital_encoder_file)

model_2_payment_encoder_file = 'label_encoder_payment.pkl'
model_2_payment_encoder = joblib.load(model_2_payment_encoder_file)

model_2_salary_encoder_file = 'label_encoder_salary.pkl'
model_2_salary_encoder = joblib.load(model_2_salary_encoder_file)


def model_2_predict_payment_plan(salary_range, marital_status):
    # Encode categorical variables
    salary_range = salary_range.replace(" ", "")
    salary_range_encoded = model_2_salary_encoder.transform([salary_range])[0]
    marital_status_encoded = model_2_marital_encoder.transform([marital_status])[
        0]

    # Create dataframe from input values with explicit feature names
    input_data = pd.DataFrame([[salary_range_encoded, marital_status_encoded]], columns=[
                              'SalaryRange', 'MaritalStatus'])

    # Remove 'PaymentPlan' column if present
    if 'PaymentPlan' in input_data.columns:
        input_data.drop('PaymentPlan', axis=1, inplace=True)
        print("'PaymentPlan' column removed from the input data.")

    # Select features
    X_input = input_data[input_feature_model_2]

    # Predict using the loaded model
    prediction = model_2.predict(X_input)[0]

    # Convert prediction back to original label
    predicted_label = model_2_payment_encoder.inverse_transform([prediction])[
        0]
    return predicted_label


### -----------------------------------Model 2 End ------------------------------------------------------####

### -----------------------------------Model 3 start ------------------------------------------------------####
# Load Model Model_3
model_3_discount_reason_file = 'discount_reason_model.pkl'
model_3_discount_reason = joblib.load(model_3_discount_reason_file)

model_3_discount_percentage_file = 'discount_percentage_model.pkl'
model_3_discount_percentage = joblib.load(model_3_discount_percentage_file)

model_3_load_reason_file = 'load_reason_model.pkl'
model_3_load_reason = joblib.load(model_3_load_reason_file)

model_3_exclusion_reason_file = 'exclusion_model.pkl'
model_3_exclusion_reason = joblib.load(model_3_exclusion_reason_file)


# Load feature names for model_3
feature_names_file = 'feature_names3.txt'
with open(feature_names_file, 'r') as f:
    input_feature_model_3 = f.read().splitlines()


# Load encoding  for model_3
model_3_discount_encoder_file = 'label_encoder_discount.pkl'
model_3_discount_encoder = joblib.load(model_3_discount_encoder_file)

model_3_load_encoder_file = 'label_encoder_load.pkl'
model_3_load_encoder = joblib.load(model_3_load_encoder_file)

model_3_exclusion_encoder_file = 'label_encoder_exclusion.pkl'
model_3_exclusion_encoder = joblib.load(model_3_exclusion_encoder_file)

# Apply discount rule based on CustomerAssociationinyears


def model_3_apply_discount_rule(customer_association_years):
    if 5 <= customer_association_years <= 10:
        return 0.05
    elif 10 < customer_association_years <= 15:
        return 0.1
    elif 15 < customer_association_years <= 20:
        return 0.15
    else:
        return 0

# Apply load percentage rule based on No.ofClaims


def model_3_apply_load_rule(num_claims):
    if num_claims == 2:
        return 0.05
    elif num_claims == 3:
        return 0.1
    elif num_claims == 4:
        return 0.15
    elif num_claims > 4:
        return 0.2
    else:
        return 0


def model_3_input_preprocess(input_data):
    # One-hot encode the 'OffenseHistory' column
    input_data = pd.get_dummies(input_data, columns=['OffenseHistory'])
    input_data = pd.get_dummies(input_data, columns=['Modified'])

    # Ensure input data columns match the features used during model training
    for feature in input_feature_model_3:
        if feature not in input_data.columns:
            input_data[feature] = 0

    # Reorder input data columns to match the order of features used during training
    input_data = input_data[input_feature_model_3]
    return input_data


def model_3_discount_reason_prediction(processed_input):
    encoded_result = model_3_discount_reason.predict(processed_input)
    return model_3_discount_encoder.inverse_transform(
        [encoded_result[0]])[0]


def model_3_discount_percentage_prediction(processed_input):
    encoded_result = model_3_discount_percentage.predict(processed_input)
    customer_association_years = processed_input['CustomerAssociationinyears'].values[0]
    encoded_result *= (1 -
                       model_3_apply_discount_rule(int(customer_association_years)))
    return int((encoded_result[0]).round())


def model_3_load_reason_prediction(processed_input):
    encoded_result = model_3_load_reason.predict(processed_input)
    return model_3_load_encoder.inverse_transform(
        [encoded_result[0]])[0]


def model_3_exclusion_reason_prediction(processed_input):
    encoded_result = model_3_exclusion_reason.predict(processed_input)
    return model_3_exclusion_encoder.inverse_transform(
        [encoded_result[0]])[0]


def model_3_load_percentage_prediction(processed_input):
    # Apply load percentage rule to LoadPercentage prediction
    num_claims = processed_input['PreviousNo.ofClaims'].values[0]
    load_percentage = model_3_apply_load_rule(int(num_claims))
    return int(load_percentage*100)

### -----------------------------------Model 3 End ------------------------------------------------------####


input_feature = input_feature_model_1 + \
    input_feature_model_2 + input_feature_model_3
print(input_feature)

# Define the layout of your app
st.set_page_config(layout="wide")

# Add a Markdown cell with CSS to set the background image
st.markdown(
    """
    <style>
    body {
        background-image: url('M_LinkedIn Cover_bw.png');
        background-size: cover;
    }
    </style>
    """,
    unsafe_allow_html=True
)


side1, side2 = st.columns([1, 1])


logo = Image.open(
    'Manomay.png')
side1.image(logo, width=200)
side1.header("Predictive UW Hub")


# Get user input for each feature in respective columns
user_input = {}

# Calculate the number of input features
input_feature_length = len(input_feature)

# Calculate the number of features to display in each column
features_per_column = (input_feature_length + 1) // 2
input_mapper = {
    "VehicleMake": "Vehicle Make",
    "VehicleModel": "Vehicle Model",
    "VehicleManufactureYear": "Vehicle Manufacture Year",
    "No.ofChildren": "Number of Children",
    "No.ofPets": "Number of Pets",
    "SalaryRange": "Salary Range",
    "MaritalStatus": "Marital Status",
    "YrsofExperience": "Years of Experience",
    "PreviousNo.ofClaims": "Previous Number of Claims",
    "OffenseHistory": "Offense History",
}

input_box = side1.container(border=True, height=610)
table_header = "<div style='font-size: 15px; font-weight: bold;'>{content}</div>"

# Code for populating user_input dictionary
col1, col2 = input_box.columns(2)
for i, input_feature_name in enumerate(input_feature):
    if i < 5 and input_feature_name != 'CustomerAssociationinyears' and input_feature_name != 'Modified':
        col1.write(table_header.format(
            content=input_mapper[input_feature_name]), unsafe_allow_html=True)
        user_input[input_feature_name] = col1.text_input(
            input_mapper[input_feature_name], label_visibility="hidden")
    elif 5 <= i < 11 and input_feature_name != 'CustomerAssociationinyears' and input_feature_name != 'Modified':
        col2.write(table_header.format(
            content=input_mapper[input_feature_name]), unsafe_allow_html=True)
        user_input[input_feature_name] = col2.text_input(
            input_mapper[input_feature_name], label_visibility="hidden")


# Check if 'CustomerAssociationinyears' is already present
if 'CustomerAssociationinyears' not in user_input:
    user_input['CustomerAssociationinyears'] = random.choice([5, 8, 10])

# Check if 'Modified' is already present
if 'Modified' not in user_input:
    user_input['Modified'] = random.choice(["Yes", "No"])


enable_animation = input_box.checkbox("Enable Animation")

# Button for prediction
if side1.button('UW Predictions'):
    if any(value == '' for value in user_input.values()):
        side2.warning("Please enter data in all fields.")
    else:
        input_data = pd.DataFrame([user_input])

        input_data_model_1 = input_data[input_feature_model_1]
        input_data_model_2 = input_data[input_feature_model_2].to_dict(orient='records')[
            0]
        input_data_model_2 = (
            input_data_model_2[input_feature_model_2[0]], input_data_model_2[input_feature_model_2[1]])

        input_data_model_3 = model_3_input_preprocess(
            input_data[input_feature_model_3])

        if enable_animation:
            side2.success("Analysing UW Predictions...")
            progress_bar = side2.progress(0)

            for i in range(1, 101):
                time.sleep(0.1)  # Simulate some processing time
                progress_bar.progress(i)

            side2.success("UW Predictions completed!")

        model_1_premium_prediction = model_1_predict_premium(input_data_model_1)

        model_1_coverage_prediction = model_1_predict_coverage(
            input_data_model_1)
        # # Calculate the total premium for each predicted value based on the percentages for all models
        # premiums = {}
        # for model_name, model_predictions in config.items():s
        #     premiums[model_name] = {}
        #     for prediction, percentage in model_predictions.items():
        #         # Extract the percentage value from the string and convert it to float
        #         percentage_value = float(percentage.split(';')[0].strip())
        #         premiums[model_name][prediction] = model_1_premium_prediction * (1 + percentage_value / 100)

        # # Now you can display the calculated premiums for all models
        # for model_name, model_premiums in premiums.items():
        #     st.write(f"Premiums for each predicted value (Model {model_name}):")
        #     for prediction, premium in model_premiums.items():
        #         st.write(f"{prediction}: ${premium:.2f}")


    
        model_2_predicted_payment_plan = model_2_predict_payment_plan(
                    *input_data_model_2)


        model_3_predicted_discount_percentage = model_3_discount_percentage_prediction(
            input_data_model_3)
        model_3_predicted_discount_reason = model_3_discount_reason_prediction(
            input_data_model_3)
        model_3_predicted_exclusion_reason = model_3_exclusion_reason_prediction(
            input_data_model_3)
        model_3_predicted_load_reason = model_3_load_reason_prediction(
            input_data_model_3)
        if model_3_predicted_load_reason == "SportsLoad":
            model_3_predicted_load_percentage = 10
        else:
            model_3_predicted_load_percentage = model_3_load_percentage_prediction(
            input_data_model_3)

        # Display the predictions
        # side2.markdown("## Predicted Result")

        # Display the predictions
        coverage = ['PersonalInjury', 'Comprehensive', 'RoadsideAssistance',
                    'Towing', 'EngineBreakdown', 'Rental', 'PetCoverage', 'TP']

        # Define colors for each model's headings
        model_colors = {
            "Model 1": "#6577B3",
            "Model 2": "#48A14D",
            "Model 3": "#ED944D"
        }

        # Function to create colored headings
        def colored_header(content, color):
            return f"<div style='font-size: 15px; font-weight: bold; color: {color};'>{content}</div>"

        # Model 1 predictions
        col1, col2, col3, col4 = side2.columns([4, 2, 2, 2])
        col1.write("")
        col2.write(colored_header("Best Price", model_colors["Model 1"]), unsafe_allow_html=True)
        col3.write(colored_header("Best Value", model_colors["Model 1"]), unsafe_allow_html=True)
        col4.write(colored_header("Best Protection", model_colors["Model 1"]), unsafe_allow_html=True)
        side2.markdown("---")

        r1, r2, r3, r4 = side2.columns([4, 2, 2, 2])
        r1.write(colored_header("Basic Premium", model_colors["Model 1"]), unsafe_allow_html=True)
        r2.write(int(model_1_premium_prediction[0]))
        r3.write(int(model_1_premium_prediction[0]))
        r4.write(int(model_1_premium_prediction[0]))

        for col in ["Third Party"]:
            r1, r2, r3, r4 = side2.columns([4, 2, 2, 2])
            r1.write(colored_header(col, model_colors["Model 1"]), unsafe_allow_html=True)
            r2.write("Yes")
            r3.write("Yes")
            r4.write("Yes")

        # Sort the coverage list alphabetically
        coverage_sorted = sorted([col for col in coverage if col != "TP"])

        pridicted_coverage = model_1_coverage_prediction[0].split(",")
        for col in coverage_sorted:
            if col == "TP":
                continue
            r1, r2, r3, r4 = side2.columns([4, 2, 2, 2])
            r1.write(colored_header(col, model_colors["Model 1"]), unsafe_allow_html=True)
            r2.write("")
            r3.write("Yes" if col in pridicted_coverage else "")
            r4.write("Yes")

        # Initialize adjusted premiums with the base premium
        adjusted_premium_col2 = model_1_premium_prediction[0]
        adjusted_premium_col3 = model_1_premium_prediction[0]
        adjusted_premium_col4 = model_1_premium_prediction[0]

        # Calculate the adjusted premium for col2
        if "Third Party" in pridicted_coverage and "Third Party" in config["model1_predictions"]:
            percentage = float(config["model1_predictions"]["Third Party"].split(";")[0].strip())
            adjusted_premium_col2 += (model_1_premium_prediction[0] * percentage / 100)

        # Calculate the adjusted premium for col4
        for col, percentage_str in config["model1_predictions"].items():
            if col != "Third Party":
                percentage = float(percentage_str.split(";")[0].strip())
                adjusted_premium_col4 += (model_1_premium_prediction[0] * percentage / 100)

        # Calculate the adjusted premium for col3
        for col in pridicted_coverage:
            if col != "TP" and col in config["model1_predictions"]:
                percentage = float(config["model1_predictions"][col].split(";")[0].strip())
                adjusted_premium_col3 += (model_1_premium_prediction[0] * percentage / 100)

        # Display the adjusted premiums in the Premium section
        r1, r2, r3, r4 = side2.columns([4, 2, 2, 2])
        r1.write(colored_header("<span style='color: #48A14D;'>Premium</span>", model_colors["Model 1"]), unsafe_allow_html=True)
        r2.write(int(adjusted_premium_col2))
        r3.write(int(adjusted_premium_col3))
        r4.write(int(adjusted_premium_col4))




        # Model 3 predictions
        side2.markdown("---")
        r1, r2 = side2.columns([4, 6])
        r1.write(colored_header("Discount Reason", model_colors["Model 3"]), unsafe_allow_html=True)
        r2.write(model_3_predicted_discount_reason)

        r1, r2 = side2.columns([4, 6])
        r1.write(colored_header("Discount Percentage", model_colors["Model 3"]), unsafe_allow_html=True)
        r2.write(model_3_predicted_discount_percentage)

        r1, r2 = side2.columns([4, 6])
        r1.write(colored_header("Load Reason", model_colors["Model 3"]), unsafe_allow_html=True)
        r2.write(model_3_predicted_load_reason)

        r1, r2 = side2.columns([4, 6])
        r1.write(colored_header("Load Percentage", model_colors["Model 3"]), unsafe_allow_html=True)
        r2.write(model_3_predicted_load_percentage)

        r1, r2 = side2.columns([4, 6])
        r1.write(colored_header("Exclusion Reason", model_colors["Model 3"]), unsafe_allow_html=True)
        r2.write(model_3_predicted_exclusion_reason)

        side2.markdown("---")
        r1, r2, r3, r4 = side2.columns([4, 2, 2, 2])
        r1.write(colored_header("Payment Plan", model_colors["Model 2"]), unsafe_allow_html=True)
        r2.write(model_2_predicted_payment_plan)
