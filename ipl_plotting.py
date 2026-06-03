import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle
import numpy as np

# Set style for better-looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def plot_win_probability_curve(match_id, save_plot=False):
    """
    Plot win probability curve for a given match simulation
    
    Parameters:
    match_id: int - The match ID to simulate
    save_plot: bool - Whether to save the plot as an image
    """
    
    # Load model and data
    pipe = pickle.load(open('pipe2.pkl', 'rb'))
    matches = pd.read_csv("matches.csv")
    deliveries = pd.read_csv("deliveries.csv")
    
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
    
    # Store data for plotting
    balls_completed = []
    win_probabilities = []
    overs_completed = []
    scores = []
    wickets_fallen = []
    
    # Simulate ball-by-ball and collect data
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
        
        # Predict win probability
        win_prob = pipe.predict_proba(input_df)[0][1]
        
        balls_completed.append(row['balls_done'])
        win_probabilities.append(win_prob * 100)
        overs_completed.append(row['balls_done'] / 6)
        scores.append(row['current_score'])
        wickets_fallen.append(row['wickets'])
    
    # Create the plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    # Main win probability curve
    ax1.plot(overs_completed, win_probabilities, linewidth=3, color='#2E86C1', alpha=0.8)
    ax1.fill_between(overs_completed, win_probabilities, alpha=0.3, color='#2E86C1')
    
    # Add 50% line
    ax1.axhline(y=50, color='red', linestyle='--', alpha=0.7, linewidth=2)
    ax1.text(max(overs_completed) * 0.8, 52, '50% Win Probability', 
             fontsize=10, color='red', alpha=0.8)
    
    # Formatting
    ax1.set_xlabel('Overs Completed', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Win Probability (%)', fontsize=12, fontweight='bold')
    ax1.set_title(f'Win Probability Curve - Match {match_id}\n{batting_team} vs {bowling_team} at {venue}', 
                  fontsize=14, fontweight='bold', pad=20)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 100)
    ax1.set_xlim(0, 20)
    
    # Add annotations for key moments
    # Find significant probability changes
    prob_changes = np.diff(win_probabilities)
    significant_changes = np.where(np.abs(prob_changes) > 10)[0]
    
    for idx in significant_changes[:3]:  # Show only first 3 significant changes
        if idx < len(overs_completed):
            ax1.annotate(f'{win_probabilities[idx]:.1f}%', 
                        xy=(overs_completed[idx], win_probabilities[idx]),
                        xytext=(10, 10), textcoords='offset points',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
                        arrowprops=dict(arrowstyle='->', color='black', alpha=0.7))
    
    # Secondary plot: Score progression
    ax2_twin = ax2.twinx()
    
    # Score line
    ax2.plot(overs_completed, scores, linewidth=2, color='green', label='Score', marker='o', markersize=2)
    ax2.set_ylabel('Score', fontsize=12, fontweight='bold', color='green')
    ax2.tick_params(axis='y', labelcolor='green')
    
    # Wickets fallen
    ax2_twin.plot(overs_completed, wickets_fallen, linewidth=2, color='red', 
                  label='Wickets', marker='x', markersize=3, alpha=0.7)
    ax2_twin.set_ylabel('Wickets Fallen', fontsize=12, fontweight='bold', color='red')
    ax2_twin.tick_params(axis='y', labelcolor='red')
    ax2_twin.set_ylim(0, 10)
    
    ax2.set_xlabel('Overs Completed', fontsize=12, fontweight='bold')
    ax2.set_title('Score and Wickets Progression', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, 20)
    
    # Add target line
    ax2.axhline(y=target, color='orange', linestyle='--', alpha=0.7, linewidth=2)
    ax2.text(max(overs_completed) * 0.8, target + 5, f'Target: {target}', 
             fontsize=10, color='orange', alpha=0.8)
    
    # Final match summary
    final_score = scores[-1] if scores else 0
    final_wickets = wickets_fallen[-1] if wickets_fallen else 0
    
    summary_text = f"Final Score: {final_score}/{final_wickets}\n"
    summary_text += f"Target: {target}\n"
    summary_text += f"Actual Winner: {actual_winner}\n"
    summary_text += f"Final Win Probability: {win_probabilities[-1]:.1f}%" if win_probabilities else "No data"
    
    plt.figtext(0.02, 0.02, summary_text, fontsize=10, 
                bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.8))
    
    plt.tight_layout()
    
    if save_plot:
        plt.savefig(f'win_probability_match_{match_id}.png', dpi=300, bbox_inches='tight')
        print(f"Plot saved as 'win_probability_match_{match_id}.png'")
    
    plt.show()
    
    return overs_completed, win_probabilities, scores, wickets_fallen

def compare_multiple_matches(match_ids, save_plot=False):
    """
    Compare win probability curves for multiple matches
    
    Parameters:
    match_ids: list - List of match IDs to compare
    save_plot: bool - Whether to save the plot
    """
    
    plt.figure(figsize=(15, 8))
    colors = ['#2E86C1', '#E74C3C', '#58D68D', '#F39C12', '#9B59B6']
    
    for i, match_id in enumerate(match_ids):
        try:
            overs, probs, _, _ = plot_win_probability_curve(match_id, save_plot=False)
            plt.plot(overs, probs, linewidth=2, label=f'Match {match_id}', 
                    color=colors[i % len(colors)], alpha=0.8)
        except Exception as e:
            print(f"Error plotting match {match_id}: {e}")
    
    plt.axhline(y=50, color='red', linestyle='--', alpha=0.7, linewidth=2)
    plt.xlabel('Overs Completed', fontsize=12, fontweight='bold')
    plt.ylabel('Win Probability (%)', fontsize=12, fontweight='bold')
    plt.title('Win Probability Comparison - Multiple Matches', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 100)
    plt.xlim(0, 20)
    
    if save_plot:
        plt.savefig('win_probability_comparison.png', dpi=300, bbox_inches='tight')
        print("Comparison plot saved as 'win_probability_comparison.png'")
    
    plt.show()

# Example usage:
if __name__ == "__main__":
    # Plot single match
    print("Plotting win probability curve for Match ID 1...")
    plot_win_probability_curve(match_id=1, save_plot=True)
    
    # Compare multiple matches
    print("\nComparing multiple matches...")
    compare_multiple_matches([1, 2, 3, 4, 5], save_plot=True)