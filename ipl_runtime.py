import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from matplotlib.patches import Rectangle
import random
import os

class IPLMatchAnalyzer:
    def __init__(self):   
        self.matches = None
        self.deliveries = None
        self.pipe = None
        self.load_data()
    
    def load_data(self):
        """Load all required data files"""
        try:
            self.matches = pd.read_csv("matches.csv")
            self.deliveries = pd.read_csv("deliveries.csv")
            self.pipe = pickle.load(open('pipe2.pkl', 'rb'))
            print("✅ All data loaded successfully!")
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return False
        return True
    
    def show_welcome(self):
        """Display welcome message and options"""
        print("\n" + "="*60)
        print("🏏 IPL MATCH WIN PROBABILITY ANALYZER 🏏")
        print("="*60)
        print(f"📊 Total matches available: {len(self.matches)}")
        print(f"🏟  Available teams: {len(self.matches['team1'].unique())}")
        print(f"🌍 Cities covered: {len(self.matches['city'].unique())}")
        print("="*60)
    
    def show_main_menu(self):
        """Display main menu options"""
        print("\n🎯 SELECT MATCH ANALYSIS MODE:")
        print("1. 📋 Browse by Team")
        print("2. ⚔  Head-to-Head Matches")
        print("3. 🎲 Random Match Selection")
        print("4. 🔍 Browse All Matches")
        print("5. 🏆 Top Exciting Matches")
        print("6. 📊 Compare Multiple Matches")
        print("7. 🚪 Exit")
        print("-" * 40)
    
    def get_user_choice(self, prompt, valid_choices):
        """Get valid user input"""
        while True:
            choice = input(prompt).strip()
            if choice in valid_choices:
                return choice
            print(f"❌ Invalid choice. Please enter: {', '.join(valid_choices)}")
    
    def display_teams(self):
        """Display available teams with numbers"""
        teams = sorted(self.matches['team1'].unique())
        print("\n📋 AVAILABLE TEAMS:")
        print("-" * 30)
        for i, team in enumerate(teams, 1):
            print(f"{i:2d}. {team}")
        return teams
    
    def display_match_list(self, matches_df, title="MATCHES"):
        """Display a list of matches with selection numbers"""
        if len(matches_df) == 0:
            print("❌ No matches found!")
            return None
        
        print(f"\n🏏 {title}:")
        print("-" * 80)
        print(f"{'No.':<4} {'ID':<4} {'Team 1':<20} {'vs':<3} {'Team 2':<20} {'Winner':<15} {'City':<15}")
        print("-" * 80)
        
        for i, (_, match) in enumerate(matches_df.iterrows(), 1):
            winner_display = match['winner'] if pd.notna(match['winner']) else "No Result"
            city_display = match['city'] if pd.notna(match['city']) else "Unknown"
            
            print(f"{i:<4} {match['id']:<4} {match['team1']:<20} vs  {match['team2']:<20} {winner_display:<15} {city_display:<15}")
        
        return matches_df
    
    def paginate_matches(self, matches_df, page_size=10):
        """Display matches in pages and allow user to select"""
        total_matches = len(matches_df)
        total_pages = (total_matches + page_size - 1) // page_size
        current_page = 1
        
        while True:
            start_idx = (current_page - 1) * page_size
            end_idx = start_idx + page_size
            page_matches = matches_df.iloc[start_idx:end_idx].reset_index(drop=True)
            
            print(f"\n📄 Page {current_page}/{total_pages} (Showing {len(page_matches)} matches)")
            displayed_matches = self.display_match_list(page_matches, f"MATCHES - Page {current_page}")
            
            print(f"\n📋 OPTIONS:")
            print(f"• Enter match number (1-{len(page_matches)}) to select")
            if current_page > 1:
                print("• 'p' for previous page")
            if current_page < total_pages:
                print("• 'n' for next page")
            print("• 'b' to go back to main menu")
            
            choice = input(f"\nYour choice: ").strip().lower()
            
            if choice == 'b':
                return None
            elif choice == 'p' and current_page > 1:
                current_page -= 1
            elif choice == 'n' and current_page < total_pages:
                current_page += 1
            else:
                try:
                    match_num = int(choice)
                    if 1 <= match_num <= len(page_matches):
                        selected_match = page_matches.iloc[match_num - 1]
                        return selected_match['id']
                    else:
                        print(f"❌ Please enter a number between 1 and {len(page_matches)}")
                except ValueError:
                    print("❌ Invalid input. Please enter a number, 'n', 'p', or 'b'")
    
    def browse_by_team(self):
        """Browse matches by team"""
        teams = self.display_teams()
        
        choice = self.get_user_choice(
            f"\nSelect team (1-{len(teams)}): ",
            [str(i) for i in range(1, len(teams) + 1)]
        )
        
        selected_team = teams[int(choice) - 1]
        team_matches = self.matches[
            (self.matches['team1'] == selected_team) | 
            (self.matches['team2'] == selected_team)
        ].copy().reset_index(drop=True)
        
        if len(team_matches) == 0:
            print(f"❌ No matches found for {selected_team}")
            return None
        
        print(f"\n🏏 Found {len(team_matches)} matches for {selected_team}")
        return self.paginate_matches(team_matches)
    
    def head_to_head_matches(self):
        """Find head-to-head matches between two teams"""
        teams = self.display_teams()
        
        print("\nSelect first team:")
        choice1 = self.get_user_choice(
            f"Team 1 (1-{len(teams)}): ",
            [str(i) for i in range(1, len(teams) + 1)]
        )
        
        print("\nSelect second team:")
        choice2 = self.get_user_choice(
            f"Team 2 (1-{len(teams)}): ",
            [str(i) for i in range(1, len(teams) + 1)]
        )
        
        team1 = teams[int(choice1) - 1]
        team2 = teams[int(choice2) - 1]
        
        if team1 == team2:
            print("❌ Please select different teams!")
            return None
        
        h2h_matches = self.matches[
            ((self.matches['team1'] == team1) & (self.matches['team2'] == team2)) |
            ((self.matches['team1'] == team2) & (self.matches['team2'] == team1))
        ].copy().reset_index(drop=True)
        
        if len(h2h_matches) == 0:
            print(f"❌ No matches found between {team1} and {team2}")
            return None
        
        team1_wins = len(h2h_matches[h2h_matches['winner'] == team1])
        team2_wins = len(h2h_matches[h2h_matches['winner'] == team2])
        
        print(f"\n⚔  {team1} vs {team2} HEAD-TO-HEAD RECORD:")
        print(f"📊 {team1}: {team1_wins} wins | {team2}: {team2_wins} wins")
        
        return self.paginate_matches(h2h_matches)
    
    def random_match_selection(self):
        """Select random matches"""
        count = self.get_user_choice(
            "\nHow many random matches to show? (1-20): ",
            [str(i) for i in range(1, 21)]
        )
        
        random_matches = self.matches.sample(int(count)).reset_index(drop=True)
        
        print(f"\n🎲 {count} Random Matches Generated")
        return self.paginate_matches(random_matches)
    
    def browse_all_matches(self):
        """Browse all matches with pagination"""
        print(f"\n🔍 Browsing all {len(self.matches)} matches")
        return self.paginate_matches(self.matches)
    
    def find_exciting_matches(self):
        """Find matches with close finishes or high-scoring games"""
        print("\n🏆 EXCITING MATCH CATEGORIES:")
        print("1. 🔥 Close Finishes (won by ≤10 runs or ≤2 wickets)")
        print("2. 🚀 High Win Margin (won by 100+ runs or 8+ wickets)")
        print("3. 🎯 Tied Matches")
        print("4. 🌟 Random Exciting Mix")
        
        choice = self.get_user_choice("Select category (1-4): ", ['1', '2', '3', '4'])
        
        if choice == '1':
            close_matches = self.matches[
                ((self.matches['win_by_runs'] > 0) & (self.matches['win_by_runs'] <= 10)) |
                ((self.matches['win_by_wickets'] > 0) & (self.matches['win_by_wickets'] <= 2))
            ].copy().reset_index(drop=True)
            
            if len(close_matches) == 0:
                print("❌ No close matches found!")
                return None
            
            print(f"\n🔥 Found {len(close_matches)} close finishes!")
            return self.paginate_matches(close_matches)
        
        elif choice == '2':
            high_margin_matches = self.matches[
                ((self.matches['win_by_runs'] > 0) & (self.matches['win_by_runs'] >= 100)) |
                ((self.matches['win_by_wickets'] > 0) & (self.matches['win_by_wickets'] >= 8))
            ].copy().reset_index(drop=True)
            
            if len(high_margin_matches) == 0:
                print("❌ No high-margin matches found!")
                return None
            
            print(f"\n🚀 Found {len(high_margin_matches)} high-margin wins!")
            return self.paginate_matches(high_margin_matches)
        
        elif choice == '3':
            tied_matches = self.matches[
                (self.matches['result'] == 'tie') | 
                (self.matches['result'].str.contains('tie', case=False, na=False))
            ].copy().reset_index(drop=True)
            
            if len(tied_matches) == 0:
                print("❌ No tied matches found!")
                return None
            
            print(f"\n🎯 Found {len(tied_matches)} tied matches!")
            return self.paginate_matches(tied_matches)
        
        else:
            exciting_mix = self.matches.sample(min(20, len(self.matches))).reset_index(drop=True)
            print(f"\n🌟 Generated {len(exciting_mix)} random exciting matches!")
            return self.paginate_matches(exciting_mix)
    
    def compare_multiple_matches(self):
        """Let user select multiple matches to compare"""
        print("\n📊 COMPARE MULTIPLE MATCHES")
        print("You can select up to 5 matches to compare")
        
        selected_matches = []
        
        for i in range(5):
            print(f"\n--- Select Match {i+1} ---")
            
            if i > 0:
                done = input("Enter 'done' to finish selection or press Enter to continue: ").strip().lower()
                if done == 'done':
                    break
            
            print("\n🎯 Choose selection method:")
            print("1. Browse by Team")
            print("2. Random Selection")
            print("3. Browse All Matches")
            
            method = self.get_user_choice("Selection method (1-3): ", ['1', '2', '3'])
            
            if method == '1':
                match_id = self.browse_by_team()
            elif method == '2':
                match_id = self.random_match_selection()
            else:
                match_id = self.browse_all_matches()
            
            if match_id:
                selected_matches.append(match_id)
                match_info = self.matches[self.matches['id'] == match_id].iloc[0]
                print(f"✅ Added: {match_info['team1']} vs {match_info['team2']} (ID: {match_id})")
            else:
                print("❌ No match selected")
        
        return selected_matches
    
    def display_ball_by_ball_probabilities(self, match_id, show_detailed=False):
        """Display ball-by-ball win probabilities in text format"""
        try:
            # Get match info
            match_info = self.matches[self.matches['id'] == match_id].iloc[0]
            venue = match_info['city']
            
            # Get innings data
            first_innings = self.deliveries[(self.deliveries['match_id'] == match_id) & (self.deliveries['inning'] == 1)]
            second_innings = self.deliveries[(self.deliveries['match_id'] == match_id) & (self.deliveries['inning'] == 2)].copy()
            
            if len(second_innings) == 0:
                print(f"❌ No second innings data for match {match_id}")
                return False
            
            # Calculate target
            target = first_innings['total_runs'].sum() + 1
            
            # Process second innings
            second_innings = second_innings[second_innings['ball'].between(1, 6)]
            second_innings = second_innings.sort_values(by=['over', 'ball']).reset_index(drop=True)
            
            # Preprocessing (same as in plot function)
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
            
            print(f"\n🏏 BALL-BY-BALL WIN PROBABILITIES")
            print(f"📋 Match: {batting_team} vs {bowling_team} (Target: {target})")
            print("=" * 100)
            
            if show_detailed:
                print(f"{'Over.Ball':<8} {'Score':<8} {'Wkts':<5} {'Runs Left':<10} {'Balls Left':<10} {'Win Prob %':<12} {'Batsman':<15} {'Bowler':<15}")
                print("-" * 100)
            else:
                print(f"{'Over.Ball':<8} {'Score':<8} {'Wkts':<5} {'Win Prob %':<12} {'Key Event':<20}")
                print("-" * 65)
            
            ball_count = 0
            prev_prob = 50.0
            
            for _, row in second_innings.iterrows():
                if row['balls_left'] < 0:
                    break
                
                ball_count += 1
                
                # Calculate win probability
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
                
                # FIX: Ensure win probability is properly converted to percentage
                win_prob_decimal = self.pipe.predict_proba(input_df)[0][1]
                win_prob_percentage = win_prob_decimal * 100
                
                over_ball = f"{row['over']}.{row['ball']}"
                score = f"{row['current_score']}/{row['wickets']}"
                
                # Determine key events
                key_event = ""
                if row['player_dismissed'] == 1:
                    key_event = "WICKET!"
                elif row['total_runs'] >= 6:
                    key_event = "SIX!"
                elif row['total_runs'] == 4:
                    key_event = "FOUR!"
                elif abs(win_prob_percentage - prev_prob) > 10:
                    key_event = "Big Swing!"
                
                if show_detailed:
                    batsman = row.get('batsman', 'Unknown')
                    bowler = row.get('bowler', 'Unknown')
                    print(f"{over_ball:<8} {score:<8} {row['wickets']:<5} {row['runs_left']:<10} {row['balls_left']:<10} {win_prob_percentage:<12.1f} {batsman:<15} {bowler:<15}")
                else:
                    # Show every 6th ball (end of over) or significant events
                    if row['ball'] == 6 or key_event or ball_count % 6 == 0:
                        print(f"{over_ball:<8} {score:<8} {row['wickets']:<5} {win_prob_percentage:<12.1f} {key_event:<20}")
                
                prev_prob = win_prob_percentage
                
                # Break if match is essentially over
                if win_prob_percentage > 99 or win_prob_percentage < 1:
                    break
            
            print("=" * 100)
            return True
            
        except Exception as e:
            print(f"❌ Error displaying probabilities for match {match_id}: {e}")
            return False
    
    def plot_win_probability_curve(self, match_id, save_plot=False):
        """Plot win probability curve for a given match"""
        try:
            # Get match info
            match_info = self.matches[self.matches['id'] == match_id].iloc[0]
            venue = match_info['city']
            actual_winner = match_info['winner']
            
            # Get innings data
            first_innings = self.deliveries[(self.deliveries['match_id'] == match_id) & (self.deliveries['inning'] == 1)]
            second_innings = self.deliveries[(self.deliveries['match_id'] == match_id) & (self.deliveries['inning'] == 2)].copy()
            
            if len(second_innings) == 0:
                print(f"❌ No second innings data for match {match_id}")
                return False
            
            # Calculate target
            target = first_innings['total_runs'].sum() + 1
            
            # Process second innings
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
            
            # Collect data for plotting
            overs_completed = []
            win_probabilities = []
            scores = []
            wickets_fallen = []
            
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
                
                # FIX: Ensure win probability is properly converted to percentage for plotting
                win_prob_decimal = self.pipe.predict_proba(input_df)[0][1]
                win_prob_percentage = win_prob_decimal * 100
                
                overs_completed.append(row['balls_done'] / 6)
                win_probabilities.append(win_prob_percentage)
                scores.append(row['current_score'])
                wickets_fallen.append(row['wickets'])
            
            # Create the plot
            try:
                plt.style.use('seaborn-v0_8')
            except:
                plt.style.use('seaborn')
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
            
            # Main win probability curve
            ax1.plot(overs_completed, win_probabilities, linewidth=3, color='#2E86C1', alpha=0.8)
            ax1.fill_between(overs_completed, win_probabilities, alpha=0.3, color='#2E86C1')
            ax1.axhline(y=50, color='red', linestyle='--', alpha=0.7, linewidth=2)
            
            ax1.set_xlabel('Overs Completed', fontsize=12, fontweight='bold')
            ax1.set_ylabel('Win Probability (%)', fontsize=12, fontweight='bold')
            ax1.set_title(f'Win Probability Curve - Match {match_id}\n{batting_team} vs {bowling_team} at {venue}', 
                          fontsize=14, fontweight='bold', pad=20)
            ax1.grid(True, alpha=0.3)
            ax1.set_ylim(0, 100)
            ax1.set_xlim(0, 20)
            
            # Score progression
            ax2_twin = ax2.twinx()
            ax2.plot(overs_completed, scores, linewidth=2, color='green', marker='o', markersize=2)
            ax2_twin.plot(overs_completed, wickets_fallen, linewidth=2, color='red', marker='x', markersize=3)
            ax2.axhline(y=target, color='orange', linestyle='--', alpha=0.7, linewidth=2)
            
            ax2.set_xlabel('Overs Completed', fontsize=12, fontweight='bold')
            ax2.set_ylabel('Score', fontsize=12, fontweight='bold', color='green')
            ax2_twin.set_ylabel('Wickets Fallen', fontsize=12, fontweight='bold', color='red')
            ax2.set_title('Score and Wickets Progression', fontsize=12, fontweight='bold')
            ax2.grid(True, alpha=0.3)
            
            # Summary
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
                print(f"📊 Plot saved as 'win_probability_match_{match_id}.png'")
            
            plt.show()
            return True
            
        except Exception as e:
            print(f"❌ Error plotting match {match_id}: {e}")
            return False
    
    def run(self):
        """Main application loop"""
        if self.matches is None:
            return
        
        self.show_welcome()
        
        while True:
            self.show_main_menu()
            choice = self.get_user_choice("Enter your choice (1-7): ", 
                                        ['1', '2', '3', '4', '5', '6', '7'])
            
            if choice == '1':
                match_id = self.browse_by_team()
            elif choice == '2':
                match_id = self.head_to_head_matches()
            elif choice == '3':
                match_id = self.random_match_selection()
            elif choice == '4':
                match_id = self.browse_all_matches()
            elif choice == '5':
                match_id = self.find_exciting_matches()
            elif choice == '6':
                match_ids = self.compare_multiple_matches()
                if match_ids and len(match_ids) > 1:
                    print(f"\n📊 Comparing {len(match_ids)} matches...")
                    for mid in match_ids:
                        # Show probabilities first, then plot
                        print(f"\n--- Match {mid} ---")
                        self.display_ball_by_ball_probabilities(mid, show_detailed=False)
                        self.plot_win_probability_curve(mid, save_plot=False)
                continue
            elif choice == '7':
                print("\n👋 Thanks for using IPL Match Analyzer!")
                break
            
            if match_id:
                print(f"\n🎯 Analyzing Match {match_id}...")
                
                # Show match details before analysis
                match_info = self.matches[self.matches['id'] == match_id].iloc[0]
                print(f"📋 Match Details:")
                print(f"   Teams: {match_info['team1']} vs {match_info['team2']}")
                print(f"   Winner: {match_info['winner']}")
                print(f"   Venue: {match_info['city']}")
                
                # Ask user what they want to see
                print(f"\n🎯 ANALYSIS OPTIONS:")
                print("1. 📊 Show Visual Plot Only")
                print("2. 📋 Show Ball-by-Ball Probabilities (Summary)")
                print("3. 📋 Show Ball-by-Ball Probabilities (Detailed)")
                print("4. 🎯 Show Both Plot and Probabilities")
                
                analysis_choice = self.get_user_choice("Choose analysis type (1-4): ", ['1', '2', '3', '4'])
                
                # Ask if user wants to save the plot
                save_choice = self.get_user_choice("\nSave plot? (y/n): ", ['y', 'n', 'Y', 'N'])
                save_plot = save_choice.lower() == 'y'
                
                success = True
                
                if analysis_choice == '1':
                    success = self.plot_win_probability_curve(match_id, save_plot)
                elif analysis_choice == '2':
                    success = self.display_ball_by_ball_probabilities(match_id, show_detailed=False)
                elif analysis_choice == '3':
                    success = self.display_ball_by_ball_probabilities(match_id, show_detailed=True)
                elif analysis_choice == '4':
                    # Show probabilities first, then plot
                    success1 = self.display_ball_by_ball_probabilities(match_id, show_detailed=False)
                    success2 = self.plot_win_probability_curve(match_id, save_plot)
                    success = success1 and success2
                
                if success:
                    print("\n✅ Analysis complete!")
                
                # Ask if user wants to continue
                continue_choice = self.get_user_choice("\nAnalyze another match? (y/n): ", ['y', 'n', 'Y', 'N'])
                if continue_choice.lower() == 'n':
                    print("\n👋 Thanks for using IPL Match Analyzer!")
                    break

# Run the application
# Run the application
if __name__ == "__main__":   
    analyzer = IPLMatchAnalyzer()
    analyzer.run()

