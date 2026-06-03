import pandas as pd
import pickle
import time

# Load model and data
pipe = pickle.load(open('pipe2.pkl', 'rb'))
matches = pd.read_csv("matches.csv")
deliveries = pd.read_csv("deliveries.csv")

# Choose a match to simulate
match_id = 1

# Get match info
match_info = matches[matches['id'] == match_id].iloc[0]
venue = match_info['city']
actual_winner = match_info['winner']

# Get first and second innings
first_innings = deliveries[(deliveries['match_id'] == match_id) & (deliveries['inning'] == 1)]
second_innings = deliveries[(deliveries['match_id'] == match_id) & (deliveries['inning'] == 2)].copy()

# Total target to chase
target = first_innings['total_runs'].sum() + 1

# Clean delivery data (only legal balls 1-6)
second_innings = second_innings[second_innings['ball'].between(1, 6)]

# Sort properly
second_innings = second_innings.sort_values(by=['over', 'ball']).reset_index(drop=True)

# Preprocessing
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

# Teams
batting_team = second_innings['batting_team'].iloc[0]
bowling_team = second_innings['bowling_team'].iloc[0]

# Output intro
print(f"\n🏏 Simulating Match ID {match_id}")
print(f"{batting_team} vs {bowling_team} at {venue}")
print(f"Target: {target}\n")

# Simulate ball-by-ball
for _, row in second_innings.iterrows():
    if row['balls_left'] < 0:
        break  # stop if simulation goes beyond 120 balls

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

    # Predict win probability
    win_prob = pipe.predict_proba(input_df)[0][1]

    over_ball = f"{int(row['over'])}.{int(row['ball'])}"
    print(f"Over {over_ball} | Runs Left: {row['runs_left']} | Balls Left: {row['balls_left']} | Win Probability: {win_prob*100:.2f}%")
    time.sleep(0.3)  # optional delay

# Final score
final_score = second_innings['current_score'].iloc[-1]
print("\n🏁 Match Summary")
print(f"{batting_team} scored: {final_score} / {second_innings['wickets'].iloc[-1]}")
print(f"Target was: {target}")
print(f"Actual Match Winner: {actual_winner}")

if final_score >= target:
    print("✅ Model result: Match won!")
else:
    print("❌ Model result: Match lost.")
