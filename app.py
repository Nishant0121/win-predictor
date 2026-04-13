import streamlit as st
import pandas as pd
import pickle
import sklearn.compose._column_transformer

# Monkey-patch _RemainderColsList if it's missing (happens when loading pickles from different versions)
if not hasattr(sklearn.compose._column_transformer, '_RemainderColsList'):
    class _RemainderColsList:
        def __init__(self, *args, **kwargs):
            pass
    sklearn.compose._column_transformer._RemainderColsList = _RemainderColsList

# Set page title
st.set_page_config(page_title="IPL Win Predictor", layout="centered")

# Load the trained model (Ensure pipe_lr.pkl is in the same directory)
pipe = pickle.load(open('ipl_win_probability_model.pkl', 'rb'))

# Define teams and cities (consistent with your training data)
teams = [
    'Chennai Super Kings', 'Deccan Chargers', 'Delhi Capitals', 'Gujarat Lions', 
    'Gujarat Titans', 'Kochi Tuskers Kerala', 'Kolkata Knight Riders', 
    'Lucknow Super Giants', 'Mumbai Indians', 'Pune Warriors', 'Punjab Kings', 
    'Rajasthan Royals', 'Rising Pune Supergiant', 'Royal Challengers Bengaluru', 
    'Sunrisers Hyderabad'
]

cities = [
    'Abu Dhabi', 'Ahmedabad', 'Bangalore', 'Bengaluru', 'Bloemfontein', 'Cape Town', 
    'Centurion', 'Chandigarh', 'Chennai', 'Cuttack', 'Delhi', 'Dharamsala', 'Dubai', 
    'Durban', 'East London', 'Guwahati', 'Hyderabad', 'Indore', 'Jaipur', 
    'Johannesburg', 'Kanpur', 'Kimberley', 'Kochi', 'Kolkata', 'Lucknow', 'Mohali', 
    'Mumbai', 'Nagpur', 'Navi Mumbai', 'Port Elizabeth', 'Pune', 'Raipur', 
    'Rajkot', 'Ranchi', 'Sharjah', 'Visakhapatnam'
]

st.title('IPL Win Probability Predictor')

col1, col2 = st.columns(2)

with col1:
    batting_team = st.selectbox('Select the Batting Team', sorted(teams))
with col2:
    bowling_team = st.selectbox('Select the Bowling Team', sorted(teams))

selected_city = st.selectbox('Select Host City', sorted(cities))

target = st.number_input('Target Score', min_value=1)

col3, col4, col5 = st.columns(3)

with col3:
    score = st.number_input('Current Score', min_value=0)
with col4:
    overs = st.number_input('Overs Completed', min_value=0.0, max_value=20.0, step=0.1)
with col5:
    wickets = st.number_input('Wickets Out', min_value=0, max_value=10)

if st.button('Predict Probability'):
    # 1. Feature Engineering from User Input
    runs_needed = target - score
    balls_left = 120 - int(overs * 6)
    wickets_left = 10 - wickets
    crr = score / overs if overs > 0 else 0
    rrr = (runs_needed * 6) / balls_left if balls_left > 0 else 0

    # 2. Prepare Input Dataframe
    input_df = pd.DataFrame({
        'batting_team': [batting_team],
        'bowling_team': [bowling_team],
        'city': [selected_city],
        'runs_needed': [runs_needed],
        'balls_left': [balls_left],
        'wickets_left': [wickets_left],
        'target_runs': [target],
        'crr': [crr],
        'rrr': [rrr]
    })

    # 3. Prediction
    result = pipe.predict_proba(input_df)
    
    loss = result[0][0]
    win = result[0][1]

    # 4. Display Results
    st.header(f"{batting_team}: {round(win * 100)}%")
    st.header(f"{bowling_team}: {round(loss * 100)}%")