# streamlit_app.py

import streamlit as st
import pandas as pd
import random
import pickle
import matplotlib.pyplot as plt

class IPLMatchAnalyzer:
    def __init__(self):
        self.matches = None
        self.deliveries = None
        self.pipe = None
        self.load_data()
    
    def load_data(self):
        try:
            self.matches = pd.read_csv("matches.csv")
            self.deliveries = pd.read_csv("deliveries.csv")
            self.pipe = pickle.load(open('pipe2.pkl', 'rb'))
            return True
        except Exception as e:
            st.error(f"Error loading data: {e}")
            return False
    
    def list_all_matches(self):
        return self.matches[['id','season','city','team1','team2','winner']]
    
    def list_teams(self):
        return sorted(self.matches['team1'].unique())
    
    def get_matches_by_team(self, team):
        return self.matches[(self.matches['team1']==team) | (self.matches['team2']==team)]
    
    def get_head_to_head(self, team1, team2):
        return self.matches[((self.matches['team1']==team1)&(self.matches['team2']==team2))|
                            ((self.matches['team1']==team2)&(self.matches['team2']==team1))]
    
    def get_random_match(self):
        return self.matches.sample(1).iloc[0]['id']
    
    def display_ball_by_ball_probabilities(self, match_id):
        try:
            match_info = self.matches[self.matches['id'] == match_id].iloc[0]
            venue = match_info['city']
            first_innings = self.deliveries[
                (self.deliveries['match_id'] == match_id) & (self.deliveries['inning'] == 1)
            ]
            second_innings = self.deliveries[
                (self.deliveries['match_id'] == match_id) & (self.deliveries['inning'] == 2)
            ].copy()

            if len(second_innings) == 0:
                st.warning(f"No second innings data for match {match_id}")
                return None

            target = first_innings['total_runs'].sum() + 1
            second_innings = second_innings[second_innings['ball'].between(1, 6)]
            second_innings = second_innings.sort_values(by=['over', 'ball']).reset_index(drop=True)

            second_innings['total_runs'] = pd.to_numeric(second_innings['total_runs'], errors='coerce')
            second_innings['current_score'] = second_innings['total_runs'].cumsum()
            second_innings['player_dismissed'] = second_innings['player_dismissed'].fillna("0")
            second_innings['player_dismissed'] = second_innings['player_dismissed'].apply(lambda x: 0 if x == "0" else 1)
            second_innings['wickets'] = second_innings['player_dismissed'].cumsum()
            second_innings['runs_left'] = target - second_innings['current_score']
            second_innings['balls_done'] = (second_innings['over'] * 6 + second_innings['ball']).astype(int)
            second_innings['balls_left'] = 120 - second_innings['balls_done']
            second_innings['wickets_left'] = 10 - second_innings['wickets']
            second_innings['cur_run_rate'] = (second_innings['current_score'] * 6) / second_innings['balls_done'].replace(0, 1)
            second_innings['req_run_rate'] = (second_innings['runs_left'] * 6) / second_innings['balls_left'].replace(0, 1)

            batting_team = second_innings['batting_team'].iloc[0]
            bowling_team = second_innings['bowling_team'].iloc[0]

            data_records = []
            for _, row in second_innings.iterrows():
                if row['balls_left'] < 0:
                    break

                input_df = pd.DataFrame([{
                    'batting_team': batting_team,
                    'bowling_team': bowling_team,
                    'city': venue,
                    'runs_left': row['runs_left'],
                    'balls_left': row['balls_left'],
                    'wickets_left': row['wickets_left'],
                    'total_runs_x': target,
                    'cur_run_rate': row['cur_run_rate'],
                    'req_run_rate': row['req_run_rate']
                }])

                probs = self.pipe.predict_proba(input_df)[0]
                batting_win_prob = probs[1] * 100
                bowling_win_prob = probs[0] * 100

                data_records.append({
                    "Over.Ball": f"{row['over']}.{row['ball']}",
                    "Score": f"{row['current_score']}/{row['wickets']}",
                    "Runs Left": row['runs_left'],
                    "Balls Left": row['balls_left'],
                    "Batting Win %": batting_win_prob,
                    "Bowling Win %": bowling_win_prob,
                    "Batsman": row.get('batsman', 'Unknown'),
                    "Bowler": row.get('bowler', 'Unknown')
                })

            return pd.DataFrame(data_records)

        except Exception as e:
            st.error(f"Error displaying probabilities: {e}")
            return None
    
    def plot_win_probability_curve(self, match_id):
        try:
            match_info = self.matches[self.matches['id'] == match_id].iloc[0]
            venue = match_info['city']

            first_innings = self.deliveries[
                (self.deliveries['match_id'] == match_id) & (self.deliveries['inning'] == 1)
            ]
            second_innings = self.deliveries[
                (self.deliveries['match_id'] == match_id) & (self.deliveries['inning'] == 2)
            ].copy()

            if len(second_innings) == 0:
                st.warning(f"No second innings data for match {match_id}")
                return None

            target = first_innings['total_runs'].sum() + 1
            second_innings = second_innings[second_innings['ball'].between(1, 6)]
            second_innings = second_innings.sort_values(by=['over', 'ball']).reset_index(drop=True)

            second_innings['total_runs'] = pd.to_numeric(second_innings['total_runs'], errors='coerce')
            second_innings['current_score'] = second_innings['total_runs'].cumsum()
            second_innings['player_dismissed'] = second_innings['player_dismissed'].fillna("0")
            second_innings['player_dismissed'] = second_innings['player_dismissed'].apply(lambda x: 0 if x == "0" else 1)
            second_innings['wickets'] = second_innings['player_dismissed'].cumsum()
            second_innings['runs_left'] = target - second_innings['current_score']
            second_innings['balls_done'] = (second_innings['over'] * 6 + second_innings['ball']).astype(int)
            second_innings['balls_left'] = 120 - second_innings['balls_done']
            second_innings['wickets_left'] = 10 - second_innings['wickets']
            second_innings['cur_run_rate'] = (second_innings['current_score'] * 6) / second_innings['balls_done'].replace(0, 1)
            second_innings['req_run_rate'] = (second_innings['runs_left'] * 6) / second_innings['balls_left'].replace(0, 1)

            batting_team = second_innings['batting_team'].iloc[0]
            bowling_team = second_innings['bowling_team'].iloc[0]

            overs_completed, batting_probs, bowling_probs = [], [], []
            for _, row in second_innings.iterrows():
                if row['balls_left'] < 0:
                    break
                input_df = pd.DataFrame([{
                    'batting_team': batting_team,
                    'bowling_team': bowling_team,
                    'city': venue,
                    'runs_left': row['runs_left'],
                    'balls_left': row['balls_left'],
                    'wickets_left': row['wickets_left'],
                    'total_runs_x': target,
                    'cur_run_rate': row['cur_run_rate'],
                    'req_run_rate': row['req_run_rate']
                }])
                probs = self.pipe.predict_proba(input_df)[0]
                batting_probs.append(probs[1] * 100)
                bowling_probs.append(probs[0] * 100)
                overs_completed.append(row['balls_done'] / 6)

            fig, ax = plt.subplots(figsize=(10, 6))
            ax.plot(overs_completed, batting_probs, label=f"{batting_team} Win %", color='blue')
            ax.plot(overs_completed, bowling_probs, label=f"{bowling_team} Win %", color='orange')
            ax.axhline(50, linestyle="--", color="red")
            ax.set_xlabel("Overs Completed")
            ax.set_ylabel("Win Probability (%)")
            ax.set_ylim(0, 100)
            ax.legend()
            st.pyplot(fig)

        except Exception as e:
            st.error(f"Error plotting probabilities: {e}")
            return None


# ===================== Streamlit UI =====================
st.title("🏏 IPL Match Win Probability Analyzer")

analyzer = IPLMatchAnalyzer()

menu = st.sidebar.radio(
    "📌 Choose an option",
    ("Browse All Matches", "Browse by Team", "Head-to-Head", "Random Match", "Specific Match ID")
)

if analyzer.matches is not None:
    if menu == "Browse All Matches":
        st.subheader("All Matches")
        st.dataframe(analyzer.list_all_matches())

        match_choice = st.selectbox("Select Match ID:", analyzer.matches['id'].tolist())
        if st.button("Show Analysis", key="all"):
            df = analyzer.display_ball_by_ball_probabilities(match_choice)
            if df is not None:
                st.dataframe(df)
                analyzer.plot_win_probability_curve(match_choice)

    elif menu == "Browse by Team":
        team_choice = st.selectbox("Select Team:", analyzer.list_teams())
        if team_choice:
            team_matches = analyzer.get_matches_by_team(team_choice)
            st.dataframe(team_matches[['id','season','city','team1','team2','winner']])

            match_choice = st.selectbox("Select Match ID:", team_matches['id'].tolist())
            if st.button("Show Analysis", key="team"):
                df = analyzer.display_ball_by_ball_probabilities(match_choice)
                if df is not None:
                    st.dataframe(df)
                    analyzer.plot_win_probability_curve(match_choice)

    elif menu == "Head-to-Head":
        team1 = st.selectbox("Select Team 1:", analyzer.list_teams())
        team2 = st.selectbox("Select Team 2:", analyzer.list_teams())
        if team1 and team2 and team1 != team2:
            head_matches = analyzer.get_head_to_head(team1, team2)
            st.dataframe(head_matches[['id','season','city','team1','team2','winner']])

            if not head_matches.empty:
                match_choice = st.selectbox("Select Match ID:", head_matches['id'].tolist())
                if st.button("Show Analysis", key="head"):
                    df = analyzer.display_ball_by_ball_probabilities(match_choice)
                    if df is not None:
                        st.dataframe(df)
                        analyzer.plot_win_probability_curve(match_choice)

    elif menu == "Random Match":
        if st.button("Pick Random Match"):
            match_choice = analyzer.get_random_match()
            st.success(f"Randomly selected Match ID: {match_choice}")
            df = analyzer.display_ball_by_ball_probabilities(match_choice)
            if df is not None:
                st.dataframe(df)
                analyzer.plot_win_probability_curve(match_choice)

    elif menu == "Specific Match ID":
        match_choice = st.number_input("Enter Match ID:", min_value=int(analyzer.matches['id'].min()), max_value=int(analyzer.matches['id'].max()))
        if st.button("Show Analysis", key="specific"):
            df = analyzer.display_ball_by_ball_probabilities(match_choice)
            if df is not None:
                st.dataframe(df)
                analyzer.plot_win_probability_curve(match_choice)





