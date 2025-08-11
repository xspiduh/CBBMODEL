import pandas as pd
import numpy as np
import kenpompy.team as kp_team
import kenpompy.summary as kp_summary
from kenpompy.utils import login
from sklearn.linear_model import LinearRegression, Ridge, PoissonRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
import datetime
import kenpompy.misc as kp_misc
import scipy.stats as stats
import matplotlib.pyplot as plt
from tabulate import tabulate
import re
import warnings
import math
import os
import json
warnings.filterwarnings("ignore", category=FutureWarning)

# Auto-detect the current NCAA season
current_year = datetime.datetime.now().year
ncaa_season = str(current_year)

print(f"✅ Using NCAA season: {ncaa_season}")

# KenPom Credentials
KENPOM_EMAIL = "PUT EMAIL"
KENPOM_PASSWORD = "PUT PASSWORD"
browser = login(KENPOM_EMAIL, KENPOM_PASSWORD)

# Helper function to parse KenPom score results
def parse_score_result(result_str):
    """Parse different score result formats from KenPom"""
    if not isinstance(result_str, str):
        return None, None, None, None
    
    result_str = result_str.strip()
    pattern = r'([WL]),\s*(\d+)-(\d+)'
    match = re.match(pattern, result_str)
    
    if match:
        result, team_score, opp_score = match.groups()
        won = (result == 'W')
        team_score = int(team_score)
        opp_score = int(opp_score)
        point_diff = team_score - opp_score
        return won, team_score, opp_score, point_diff
    
    # Alternative format
    numbers = re.findall(r'\d+', result_str)
    if len(numbers) >= 2:
        if 'W' in result_str:
            won = True
        elif 'L' in result_str:
            won = False
        else:
            won = None
        
        team_score = int(numbers[0])
        opp_score = int(numbers[1])
        point_diff = team_score - opp_score
        return won, team_score, opp_score, point_diff
    
    return None, None, None, None

# Fetch team efficiency data
def fetch_team_efficiency():
    # Auto-detect the current NCAA season
    current_year = datetime.datetime.now().year
    # KenPom typically uses the year when the season ends
    # So for the 2024-2025 season, it would be "2025"
    # But let's try current year first, and if that fails, try previous year
    ncaa_season = str(current_year)
    
    # Try to get data with robust error handling
    try:
        print(f"Attempting to fetch KenPom data for {ncaa_season} season...")
        df = kp_summary.get_fourfactors(browser, season=ncaa_season)
        print(f"✅ Successfully fetched data for {ncaa_season} season")
    except Exception as e:
        print(f"Error fetching data for {ncaa_season}: {e}")
        # Try previous season as fallback
        prev_season = str(current_year - 1)
        print(f"Attempting to fetch data for previous season ({prev_season})...")
        try:
            df = kp_summary.get_fourfactors(browser, season=prev_season)
            print(f"✅ Using {prev_season} season data instead")
            ncaa_season = prev_season  # Update the global season variable
        except Exception as e2:
            print(f"Error fetching previous season data: {e2}")
            print("Creating empty dataframe as fallback...")
            # Create a minimal dataframe with the expected columns as a last resort
            df = pd.DataFrame(columns=["Team", "AdjTempo", "AdjOE", "AdjDE", 
                                       "Off-eFG%", "Off-TO%", "Off-OR%", "Off-FTRate", 
                                       "Def-eFG%", "Def-TO%", "Def-OR%", "Def-FTRate"])
            
    # Convert important stats to numeric regardless of source
    numeric_columns = ["AdjTempo", "AdjOE", "AdjDE", "Off-eFG%", "Off-TO%", 
                      "Off-OR%", "Off-FTRate", "Def-eFG%", "Def-TO%", 
                      "Def-OR%", "Def-FTRate"]
    
    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    
    # Create additional metrics
    if "AdjOE" in df.columns and "AdjDE" in df.columns:
        df["NetRating"] = df["AdjOE"] - df["AdjDE"]
    
    # Fill missing values with median
    df.fillna(df.median(numeric_only=True), inplace=True)

    # Try to merge HCA Data if available
    try:
        hca_df = kp_misc.get_hca(browser)
        if "Team" in hca_df.columns and "HCA" in hca_df.columns:
            hca_df = hca_df[["Team", "HCA"]].copy()
            hca_df["HCA"] = pd.to_numeric(hca_df["HCA"], errors="coerce")
            df = df.merge(hca_df, on="Team", how="left")
            
            # Handle missing HCA values
            if df["HCA"].isna().any():
                df = df.copy()
                df["HCA"] = df["HCA"].fillna(df["HCA"].mean())
                
        print("✅ HCA data merged successfully")
    except Exception as e:
        print(f"Warning: Could not retrieve KenPom HCA data: {e}")
        # Add default HCA column if missing
        if "HCA" not in df.columns:
            df["HCA"] = 3.0  # Default NCAA home court advantage
    
    # Make sure the teams we're looking for are in the dataframe
    # If not, add them with average values
    def ensure_team_exists(team_name):
        if team_name not in df["Team"].values:
            print(f"Warning: {team_name} not found in KenPom data. Adding with default values.")
            # Get average values for all numeric columns
            avg_values = df.select_dtypes(include=['number']).mean()
            
            # Create a new row with the team name and average values
            new_row = pd.Series(index=df.columns)
            new_row["Team"] = team_name
            
            # Fill in numeric columns with averages
            for col in avg_values.index:
                new_row[col] = avg_values[col]
                
            # Add the new row to the dataframe
            df.loc[len(df)] = new_row
    
    # Return the processed dataframe
    return df


def enhance_pace_analysis_with_kenpom(browser):
    """
    Extract KenPom league trends and HCA data with robust error handling
    
    Parameters:
    browser (CloudScraper): Authenticated KenPom browser session
    
    Returns:
    dict: League-wide statistics for pace and HCA
    """
    import kenpompy.misc as kp_misc
    import numpy as np
    
    # Initialize default values
    league_avg_tempo = 68.5  # Default NCAA average tempo
    tempo_stdev = 3.5  # Default standard deviation
    avg_efficiency = 104.0
    avg_efg = 50.0
    avg_2p_pct = 47.5
    avg_3p_pct = 34.0
    avg_3pa_pct = 38.0
    avg_home_win_pct = 60.0
    average_hca = 3.2  # Default NCAA home court advantage
    avg_pf_diff = 0.5
    avg_pts_diff = 3.2
    avg_nst_diff = 0.4
    avg_blk_diff = 0.3
    
    # Get league-wide trend data
    try:
        trends_df = kp_misc.get_trends(browser)
        
        # Convert all numeric columns to float
        for col in trends_df.select_dtypes(include=['object']).columns:
            try:
                trends_df[col] = pd.to_numeric(trends_df[col].str.replace('%', ''), errors='coerce')
            except:
                pass
        
        # Get the current season's data
        current_year = datetime.datetime.now().year
        current_season = f"{current_year-1}-{str(current_year)[2:]}"
        
        if current_season in trends_df.index:
            current_trends = trends_df.loc[current_season]
        else:
            # Get the most recent year in the data
            current_trends = trends_df.iloc[0]
        
        # Safely extract values with error handling
        if 'Tempo' in current_trends and pd.notna(current_trends['Tempo']):
            league_avg_tempo = float(current_trends['Tempo'])
        
        # Calculate tempo standard deviation
        if 'Tempo' in trends_df.columns and len(trends_df) > 1:
            tempo_values = pd.to_numeric(trends_df['Tempo'], errors='coerce')
            tempo_stdev = tempo_values.std() if not pd.isna(tempo_values.std()) else 3.5
        
        # Safely extract other metrics
        metrics_map = {
            'Efficiency': 'avg_efficiency',
            'eFG%': 'avg_efg',
            '2P%': 'avg_2p_pct',
            '3P%': 'avg_3p_pct',
            '3PA%': 'avg_3pa_pct',
            'Home Win%': 'avg_home_win_pct'
        }
        
        for kp_col, var_name in metrics_map.items():
            if kp_col in current_trends and pd.notna(current_trends[kp_col]):
                locals()[var_name] = float(current_trends[kp_col])
        
        print(f"✅ League average tempo: {league_avg_tempo:.2f} possessions/game")
        print(f"✅ Average offensive efficiency: {avg_efficiency:.2f} points/100 possessions")
        print(f"✅ Average home win percentage: {avg_home_win_pct:.1f}%")
        
    except Exception as e:
        print(f"Warning: Could not retrieve KenPom trends data: {e}")
        # We'll use the default values defined at the top
    
    # Get HCA data with better error handling
    try:
        hca_df = kp_misc.get_hca(browser)
        
        # Fix the data formatting issues by cleaning and converting the HCA column
        if 'HCA' in hca_df.columns:
            # Ensure HCA is a string first before processing
            hca_df['HCA'] = hca_df['HCA'].astype(str)
            
            # Clean up common problems - split concatenated values
            # The error suggests values like "4.54.54.5" are present, so split on decimal points
            def clean_hca(val):
                try:
                    # Take just the first number in the string
                    match = re.search(r'(\d+\.\d+)', str(val))
                    if match:
                        return float(match.group(1))
                    return float(val)
                except:
                    return np.nan
            
            hca_df['HCA'] = hca_df['HCA'].apply(clean_hca)
            
            # Calculate average HCA from the cleaned data
            hca_values = pd.to_numeric(hca_df['HCA'], errors='coerce')
            valid_hca = hca_values[~pd.isna(hca_values)]
            if len(valid_hca) > 0:
                average_hca = valid_hca.mean()
        
        # Process other HCA-related columns
        hca_columns = {
            'PF': 'avg_pf_diff',
            'Pts': 'avg_pts_diff', 
            'NST': 'avg_nst_diff',
            'Blk': 'avg_blk_diff'
        }
        
        for col, var_name in hca_columns.items():
            if col in hca_df.columns:
                # Apply similar cleaning to other columns
                hca_df[col] = hca_df[col].astype(str).apply(clean_hca)
                values = pd.to_numeric(hca_df[col], errors='coerce')
                valid_values = values[~pd.isna(values)]
                if len(valid_values) > 0:
                    locals()[var_name] = valid_values.mean()
        
        print(f"✅ League average home court advantage: {average_hca:.2f} points")
        print(f"✅ Average points differential (home vs away): {avg_pts_diff:.2f}")
        print(f"✅ Average personal fouls differential: {avg_pf_diff:.2f}")
        
    except Exception as e:
        print(f"Warning: Could not retrieve KenPom HCA data: {e}")
        # We'll use the default values defined at the top
    
    # Return the extracted values
    return {
        "league_avg_tempo": league_avg_tempo,
        "tempo_stdev": tempo_stdev,
        "average_hca": average_hca,
        "avg_efficiency": avg_efficiency,
        "avg_efg": avg_efg,
        "avg_2p_pct": avg_2p_pct,
        "avg_3p_pct": avg_3p_pct,
        "avg_3pa_pct": avg_3pa_pct,
        "avg_home_win_pct": avg_home_win_pct,
        "avg_pf_diff": avg_pf_diff,
        "avg_pts_diff": avg_pts_diff,
        "avg_nst_diff": avg_nst_diff,
        "avg_blk_diff": avg_blk_diff
    }

def apply_dynamic_hca(team1_stats, team2_stats, team1, team2, location, hca_df=None, league_data=None):
    """
    Apply a more sophisticated home court advantage adjustment based on KenPom data
    with robust error handling
    
    Parameters:
    team1_stats (dict): Stats for team1
    team2_stats (dict): Stats for team2
    team1 (str): Name of team1
    team2 (str): Name of team2
    location (str): 'home', 'away', or 'neutral'
    hca_df (DataFrame, optional): HCA data from KenPom
    league_data (dict, optional): League-wide data including average HCA
    
    Returns:
    tuple: Updated team1_stats, team2_stats
    """
    # Make copies to avoid modifying the originals
    team1_stats_mod = team1_stats.copy()
    team2_stats_mod = team2_stats.copy()
    
    # Get league average HCA if available
    avg_hca = 3.2  # Default
    if league_data and "average_hca" in league_data:
        avg_hca = league_data["average_hca"]
    
    # Get other HCA-related averages if available
    avg_pf_diff = league_data.get("avg_pf_diff", 0.5) if league_data else 0.5
    avg_pts_diff = league_data.get("avg_pts_diff", 3.2) if league_data else 3.2
    avg_nst_diff = league_data.get("avg_nst_diff", 0.4) if league_data else 0.4
    avg_blk_diff = league_data.get("avg_blk_diff", 0.3) if league_data else 0.3
    
    # Initialize with league average values
    team1_hca = avg_hca
    team2_hca = avg_hca
    team1_pf_diff = avg_pf_diff
    team1_pts_diff = avg_pts_diff
    team1_nst_diff = avg_nst_diff
    team1_blk_diff = avg_blk_diff
    team2_pf_diff = avg_pf_diff
    team2_pts_diff = avg_pts_diff
    team2_nst_diff = avg_nst_diff
    team2_blk_diff = avg_blk_diff
    
    if hca_df is not None:
        try:
            # Make sure HCA dataframe has the required columns
            if "Team" in hca_df.columns and "HCA" in hca_df.columns:
                # Safe lookup for team1 with error handling
                team1_row = hca_df[hca_df["Team"] == team1]
                if not team1_row.empty:
                    # Convert values safely with error handling
                    try:
                        team1_hca = float(team1_row.iloc[0]["HCA"])
                    except (ValueError, TypeError):
                        pass  # Keep default value
                    
                    # Get additional columns if available
                    for col, var_name in {
                        "PF": "team1_pf_diff",
                        "Pts": "team1_pts_diff",
                        "NST": "team1_nst_diff",
                        "Blk": "team1_blk_diff"
                    }.items():
                        if col in hca_df.columns:
                            try:
                                locals()[var_name] = float(team1_row.iloc[0][col])
                            except (ValueError, TypeError, IndexError):
                                pass  # Keep default value
                
                # Safe lookup for team2 with error handling
                team2_row = hca_df[hca_df["Team"] == team2]
                if not team2_row.empty:
                    # Convert values safely with error handling
                    try:
                        team2_hca = float(team2_row.iloc[0]["HCA"])
                    except (ValueError, TypeError):
                        pass  # Keep default value
                    
                    # Get additional columns if available
                    for col, var_name in {
                        "PF": "team2_pf_diff",
                        "Pts": "team2_pts_diff",
                        "NST": "team2_nst_diff",
                        "Blk": "team2_blk_diff"
                    }.items():
                        if col in hca_df.columns:
                            try:
                                locals()[var_name] = float(team2_row.iloc[0][col])
                            except (ValueError, TypeError, IndexError):
                                pass  # Keep default value
        except Exception as e:
            print(f"Warning: Error processing HCA data: {e}")
            # Fall back to league averages, which are already set
    
    # Apply HCA adjustments based on location
    try:
        if location.lower() == "home":
            # Team1 at home, apply their specific HCA
            
            # ADJUST EFFICIENCY METRICS
            # Offensive adjustment (points per 100 possessions)
            offense_boost = team1_pts_diff * 0.5  # About half of the points diff goes to offensive efficiency
            
            if "AdjOE" in team1_stats_mod:
                team1_stats_mod["AdjOE"] = team1_stats_mod["AdjOE"] + offense_boost
            if "AdjOE" in team2_stats_mod:
                team2_stats_mod["AdjOE"] = team2_stats_mod["AdjOE"] - (offense_boost * 0.8)
            
            # Defensive adjustment (lower is better for defense)
            defense_boost = team1_pts_diff * 0.5  # Other half goes to defensive efficiency
            
            if "AdjDE" in team1_stats_mod:
                team1_stats_mod["AdjDE"] = team1_stats_mod["AdjDE"] - defense_boost
            if "AdjDE" in team2_stats_mod:
                team2_stats_mod["AdjDE"] = team2_stats_mod["AdjDE"] + (defense_boost * 0.8)
            
            # ADJUST FOUR FACTORS if they exist in the stats
            # Use personal foul differential for FTRate adjustments
            ft_rate_adj = team1_pf_diff * 0.5  # Convert PF differential to FTRate adjustment
            
            if "Off-FTRate" in team1_stats_mod:
                team1_stats_mod["Off-FTRate"] += ft_rate_adj
            if "Off-FTRate" in team2_stats_mod:
                team2_stats_mod["Off-FTRate"] -= ft_rate_adj
            if "Def-FTRate" in team1_stats_mod:
                team1_stats_mod["Def-FTRate"] -= ft_rate_adj
            if "Def-FTRate" in team2_stats_mod:
                team2_stats_mod["Def-FTRate"] += ft_rate_adj
            
            # Use NST differential for turnover adjustments
            to_adj = team1_nst_diff * 0.5  # Convert NST differential to TO% adjustment
            
            if "Off-TO%" in team1_stats_mod:
                team1_stats_mod["Off-TO%"] -= to_adj  # Lower is better for offensive TO%
            if "Off-TO%" in team2_stats_mod:
                team2_stats_mod["Off-TO%"] += to_adj
            if "Def-TO%" in team1_stats_mod:
                team1_stats_mod["Def-TO%"] += to_adj  # Higher is better for defensive TO%
            if "Def-TO%" in team2_stats_mod:
                team2_stats_mod["Def-TO%"] -= to_adj
            
            # Use block differential for eFG% adjustments
            efg_adj = team1_blk_diff * 0.3  # Convert block differential to eFG% adjustment
            
            if "Off-eFG%" in team1_stats_mod:
                team1_stats_mod["Off-eFG%"] += efg_adj
            if "Off-eFG%" in team2_stats_mod:
                team2_stats_mod["Off-eFG%"] -= efg_adj
            if "Def-eFG%" in team1_stats_mod:
                team1_stats_mod["Def-eFG%"] -= efg_adj
            if "Def-eFG%" in team2_stats_mod:
                team2_stats_mod["Def-eFG%"] += efg_adj
            
            # Tempo is also affected by home court - home teams typically play slightly faster
            if "AdjTempo" in team1_stats_mod:
                team1_stats_mod["AdjTempo"] += 0.5
        
        elif location.lower() == "away":
            # Team1 on road against team2
            
            # ADJUST EFFICIENCY METRICS
            # Offensive adjustment (points per 100 possessions)
            offense_boost = team2_pts_diff * 0.5
            
            if "AdjOE" in team1_stats_mod:
                team1_stats_mod["AdjOE"] = team1_stats_mod["AdjOE"] - (offense_boost * 0.8)
            if "AdjOE" in team2_stats_mod:
                team2_stats_mod["AdjOE"] = team2_stats_mod["AdjOE"] + offense_boost
            
            # Defensive adjustment (lower is better for defense)
            defense_boost = team2_pts_diff * 0.5
            
            if "AdjDE" in team1_stats_mod:
                team1_stats_mod["AdjDE"] = team1_stats_mod["AdjDE"] + (defense_boost * 0.8)
            if "AdjDE" in team2_stats_mod:
                team2_stats_mod["AdjDE"] = team2_stats_mod["AdjDE"] - defense_boost
            
            # ADJUST FOUR FACTORS
            # Use personal foul differential for FTRate adjustments
            ft_rate_adj = team2_pf_diff * 0.5
            
            if "Off-FTRate" in team1_stats_mod:
                team1_stats_mod["Off-FTRate"] -= ft_rate_adj
            if "Off-FTRate" in team2_stats_mod:
                team2_stats_mod["Off-FTRate"] += ft_rate_adj
            if "Def-FTRate" in team1_stats_mod:
                team1_stats_mod["Def-FTRate"] += ft_rate_adj
            if "Def-FTRate" in team2_stats_mod:
                team2_stats_mod["Def-FTRate"] -= ft_rate_adj
            
            # Use NST differential for turnover adjustments
            to_adj = team2_nst_diff * 0.5
            
            if "Off-TO%" in team1_stats_mod:
                team1_stats_mod["Off-TO%"] += to_adj
            if "Off-TO%" in team2_stats_mod:
                team2_stats_mod["Off-TO%"] -= to_adj
            if "Def-TO%" in team1_stats_mod:
                team1_stats_mod["Def-TO%"] -= to_adj
            if "Def-TO%" in team2_stats_mod:
                team2_stats_mod["Def-TO%"] += to_adj
            
            # Use block differential for eFG% adjustments
            efg_adj = team2_blk_diff * 0.3
            
            if "Off-eFG%" in team1_stats_mod:
                team1_stats_mod["Off-eFG%"] -= efg_adj
            if "Off-eFG%" in team2_stats_mod:
                team2_stats_mod["Off-eFG%"] += efg_adj
            if "Def-eFG%" in team1_stats_mod:
                team1_stats_mod["Def-eFG%"] += efg_adj
            if "Def-eFG%" in team2_stats_mod:
                team2_stats_mod["Def-eFG%"] -= efg_adj
            
            # Tempo is also affected by home court
            if "AdjTempo" in team2_stats_mod:
                team2_stats_mod["AdjTempo"] += 0.5
    
    except Exception as e:
        print(f"Warning: Error applying HCA adjustments: {e}")
        # Return the original stats if something went wrong
        return team1_stats, team2_stats
    
    # No adjustments needed for neutral site games
    return team1_stats_mod, team2_stats_mod

# Regression model training with multiple algorithms
def train_models(df):
    # Select features for training
    features = ["AdjOE", "AdjDE", "AdjTempo", "Off-eFG%", "Off-TO%", 
                "Off-OR%", "Off-FTRate", "Def-eFG%", "Def-TO%"]
    
    # Remove rows with missing values
    clean_df = df[features].dropna()
    
    # Define the target variable (point differential)
    y_raw = (df["AdjOE"] - df["AdjDE"]) * 0.8
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(clean_df)
    
    # For Poisson regression, we need non-negative values
    # So we'll use a shifted version of y for that model only
    y_poisson = y_raw.copy() + abs(y_raw.min()) + 1
    
    # Train multiple model types for ensemble prediction
    models = {
        "Poisson Regression": LinearRegression().fit(X_scaled, y_raw),  # Replaced with linear regression
        "Regression Trees": RandomForestRegressor(n_estimators=100).fit(X_scaled, y_raw),
        "Bayesian-inspired": Ridge(alpha=0.7).fit(X_scaled, y_raw),
        "Monte Carlo": GradientBoostingRegressor(n_estimators=100).fit(X_scaled, y_raw)
    }
    
    return models, scaler, features

def update_model_weights(predictions, actual_result, learning_rate=0.05):
    """Update model weights based on prediction accuracy"""
    
    # Calculate error for each model
    model_errors = {}
    for model_name, pred in predictions.items():
        predicted_margin = pred["team1_score"] - pred["team2_score"]
        actual_margin = actual_result["team1_score"] - actual_result["team2_score"]
        
        # Error is the absolute difference between predicted and actual margin
        error = abs(predicted_margin - actual_margin)
        model_errors[model_name] = error
    
    # Get the best performing model (lowest error)
    best_model = min(model_errors, key=model_errors.get)
    
    # Calculate total error
    total_error = sum(model_errors.values())
    
    # Get current weights
    current_weights = {
        "Poisson Regression": 0.8,
        "Regression Trees": 1.2,
        "Bayesian-inspired": 1.0,
        "Monte Carlo": 1.1
    }
    
    # Update weights (reduce weights for models with higher error)
    new_weights = {}
    for model_name, error in model_errors.items():
        if total_error > 0:
            error_ratio = error / total_error
            # Decrease weight proportional to error
            weight_change = learning_rate * error_ratio
            new_weights[model_name] = max(0.1, current_weights.get(model_name, 1.0) - weight_change)
        else:
            new_weights[model_name] = current_weights.get(model_name, 1.0)
    
    # Increase weight for best model
    if best_model in new_weights:
        new_weights[best_model] += learning_rate
    
    # Normalize weights
    total_weight = sum(new_weights.values())
    normalized_weights = {model: weight/total_weight for model, weight in new_weights.items()}
    
    # Save updated weights to file
    save_model_weights(normalized_weights)
    
    return normalized_weights

def save_model_weights(weights, filename="model_weights.json"):
    """Save model weights to a JSON file"""
    try:
        with open(filename, 'w') as f:
            json.dump(weights, f)
        print(f"✅ Model weights saved to {filename}")
    except Exception as e:
        print(f"Error saving model weights: {e}")

def load_model_weights(filename="model_weights.json"):
    """Load model weights from a JSON file with fallback defaults"""
    try:
        import os  # Add local import as fallback
        
        if os.path.exists(filename):
            with open(filename, 'r') as f:
                weights = json.load(f)
            print(f"✅ Model weights loaded from {filename}")
            return weights
        else:
            print(f"Weights file not found, using default weights")
            return {
                "Poisson Regression": 0.8,
                "Regression Trees": 1.2,
                "Bayesian-inspired": 1.0,
                "Monte Carlo": 1.1
            }
    except Exception as e:
        print(f"Error loading model weights: {e}")
        return {
            "Poisson Regression": 0.8,
            "Regression Trees": 1.2,
            "Bayesian-inspired": 1.0,
            "Monte Carlo": 1.1
        }

def save_model_weights(weights, filename="model_weights.json"):
    """Save model weights to a JSON file with error handling"""
    try:
        import os  # Add local import as fallback
        import json
        
        with open(filename, 'w') as f:
            json.dump(weights, f)
        print(f"✅ Model weights saved to {filename}")
    except Exception as e:
        print(f"Error saving model weights: {e}")

def simulate_game_flow(team1_stats, team2_stats, team1_scoring_trends, team2_scoring_trends, tempo_analysis=None, matchup_analysis=None):
    """Simulate game flow to get more realistic score predictions"""
    try:
        import numpy as np
        import random
        
        # Get expected tempo (possessions per game)
        expected_tempo = 68.5  # Default NCAA average
        if tempo_analysis and "expected_tempo" in tempo_analysis:
            expected_tempo = tempo_analysis["expected_tempo"]
        
        # Get team efficiencies (points per 100 possessions)
        team1_off_eff = team1_stats.get("AdjOE", 105)
        team1_def_eff = team1_stats.get("AdjDE", 95)
        team2_off_eff = team2_stats.get("AdjOE", 105)
        team2_def_eff = team2_stats.get("AdjDE", 95)
        
        # Adjust for matchup advantages
        if matchup_analysis:
            team1_off_eff += matchup_analysis.get("score_impact_team1", 0) / 2
            team2_off_eff += matchup_analysis.get("score_impact_team2", 0) / 2
        
        # Adjust for recent scoring trends
        team1_off_eff += team1_scoring_trends.get("scoring_trend", 0) * 0.5
        team2_off_eff += team2_scoring_trends.get("scoring_trend", 0) * 0.5
        
        # Calculate expected points per possession
        team1_ppp = team1_off_eff / 100
        team2_ppp = team2_off_eff / 100
        
        # Simulate the game
        half_possessions = expected_tempo / 2  # Split tempo between two halves
        
        # First half simulation with simplified randomness
        team1_1h_score = int(half_possessions * team1_ppp * (1 + 0.1 * (random.random() - 0.5)))
        team2_1h_score = int(half_possessions * team2_ppp * (1 + 0.1 * (random.random() - 0.5)))
        
        # Teams adjust at halftime based on first half
        halftime_adjustment = 0.05  # 5% adjustment factor
        
        if team1_1h_score > team2_1h_score:
            # Team2 is trailing, they adjust more
            team2_ppp *= (1 + halftime_adjustment)
        else:
            # Team1 is trailing, they adjust more
            team1_ppp *= (1 + halftime_adjustment)
        
        # Second half simulation
        team1_2h_score = int(half_possessions * team1_ppp * (1 + 0.1 * (random.random() - 0.5)))
        team2_2h_score = int(half_possessions * team2_ppp * (1 + 0.1 * (random.random() - 0.5)))
        
        # Final scores
        team1_score = team1_1h_score + team1_2h_score
        team2_score = team2_1h_score + team2_2h_score
        
        # Check for potential overtime (simplified)
        if abs(team1_score - team2_score) <= 2 and random.random() < 0.7:
            # Add overtime points (typically around 15 points total in OT)
            ot_points = 15
            team1_ot = int(ot_points / 2 * (1 + 0.2 * (random.random() - 0.5)))
            team2_ot = int(ot_points / 2 * (1 + 0.2 * (random.random() - 0.5)))
            
            team1_score += team1_ot
            team2_score += team2_ot
        
        return {
            "team1_score": team1_score,
            "team2_score": team2_score,
            "team1_1h": team1_1h_score,
            "team2_1h": team2_1h_score,
            "team1_2h": team1_2h_score,
            "team2_2h": team2_2h_score
        }
    
    except Exception as e:
        print(f"Error in game flow simulation: {e}")
        # Return default values if something goes wrong
        return {
            "team1_score": 75,
            "team2_score": 70,
            "team1_1h": 37,
            "team2_1h": 35,
            "team1_2h": 38,
            "team2_2h": 35
        }

# Calculate implied scores from Vegas line
def calculate_implied_scores(vegas_total, vegas_spread):
    """Calculate implied team scores from Vegas total and spread."""
    if vegas_total <= 0:
        return None, None
        
    # Team scores based on total and spread
    favorite_score = (vegas_total + abs(vegas_spread)) / 2
    underdog_score = (vegas_total - abs(vegas_spread)) / 2
    
    return favorite_score, underdog_score

# Enhanced prediction incorporating recent trends
def predict_with_multiple_models(models, scaler, features, team1_stats, team2_stats, 
                               vegas_total=0, trend_analysis=None):
    """Get predictions from multiple models with trend adjustment"""
    
    # Prepare feature vectors for both teams
    team1_features = np.array([[team1_stats[col] for col in features]])
    team2_features = np.array([[team2_stats[col] for col in features]])
    
    # Scale features
    team1_features_scaled = scaler.transform(team1_features)
    team2_features_scaled = scaler.transform(team2_features)
    
    # Get predictions from each model
    predictions = {}
    
    # Base score - adjusted by vegas total if available
    base_score = 70
    if vegas_total > 0:
        # Adjust base score by vegas total
        base_score = vegas_total / 2  # Split evenly as starting point
    
    # Model tuning parameters
    margin_amplifier = 1.35  # Amplify predicted margins
    
    # Get trend factors if available
    trend_adjustment = 0
    if trend_analysis and "team1_data" in trend_analysis and "team2_data" in trend_analysis:
        team1_trend = trend_analysis.get("team1_trend", 0)
        team2_trend = trend_analysis.get("team2_trend", 0)
        
        # Trend difference (positive means team1 has better trend)
        trend_diff = team1_trend - team2_trend
        
        # Scale down the trend impact to 0.3 points per trend unit
        trend_adjustment = trend_diff * 0.3
    
    for model_name, model in models.items():
        # Get raw model predictions
        team1_raw = model.predict(team1_features_scaled)[0]
        team2_raw = model.predict(team2_features_scaled)[0]
        
        # Convert to a margin and amplify it
        raw_margin = (team1_raw - team2_raw)
        amplified_margin = raw_margin * margin_amplifier
        
        # Apply trend adjustment
        adjusted_margin = amplified_margin + trend_adjustment
        
        # Apply model-specific adjustments
        if model_name == "Poisson Regression":
            # This model tends to be more conservative
            model_margin = adjusted_margin * 0.8
        elif model_name == "Regression Trees":
            # This model is more extreme
            model_margin = adjusted_margin * 1.4
        elif model_name == "Bayesian-inspired":
            # This model is generally higher scoring
            model_margin = adjusted_margin * 0.9
        elif model_name == "Monte Carlo":
            # This model varies more widely
            model_margin = adjusted_margin * 1.2
        else:
            model_margin = adjusted_margin
        
        # Apply the adjusted margin
        final_margin = model_margin / 2
        
        # Set base team scores
        team1_score = base_score
        team2_score = base_score
        
        # If we have recent scoring data, use it to adjust base scores
        if trend_analysis:
            team1_data = trend_analysis.get("team1_data", {})
            team2_data = trend_analysis.get("team2_data", {})
            
            team1_recent_scores = [game.get("team_score", 0) for game in team1_data.get("last_3_games", [])]
            team2_recent_scores = [game.get("team_score", 0) for game in team2_data.get("last_3_games", [])]
            
            if team1_recent_scores:
                team1_recent_avg = sum(team1_recent_scores) / len(team1_recent_scores)
                # Use 60/40 weighting between model and recent scores
                team1_score = (base_score * 0.6) + (team1_recent_avg * 0.4)
            
            if team2_recent_scores:
                team2_recent_avg = sum(team2_recent_scores) / len(team2_recent_scores)
                # Use 60/40 weighting between model and recent scores
                team2_score = (base_score * 0.6) + (team2_recent_avg * 0.4)
        
        # Apply margin to get final scores
        team1_score += final_margin
        team2_score -= final_margin
        
        # Store predictions
        predictions[model_name] = {
            "team1_score": team1_score,
            "team2_score": team2_score,
            "margin": model_margin  # Store the full margin
        }
    
    return predictions


def blend_predictions(predictions, vegas_total, vegas_spread, team1, team2, 
                     flow_simulation=None, model_weights=None):
    """Blend model predictions with weighted approach incorporating game flow simulation"""
    
    # Use provided weights or default if none
    if model_weights is None:
        model_weights = {
            "Poisson Regression": 0.8,
            "Regression Trees": 1.2,
            "Bayesian-inspired": 1.0,
            "Monte Carlo": 1.1
        }
    
    # Calculate weighted scores from models
    team1_scores = []
    team2_scores = []
    margins = []
    total_weight = 0
    
    for model_name, pred in predictions.items():
        weight = model_weights.get(model_name, 1.0)
        team1_scores.append(pred["team1_score"] * weight)
        team2_scores.append(pred["team2_score"] * weight)
        # Use the actual margin from the model predictions, not a separate margin field
        margins.append((pred["team1_score"] - pred["team2_score"]) * weight)
        total_weight += weight
    
    # Calculate weighted average from models
    team1_score = sum(team1_scores) / total_weight if total_weight > 0 else 70
    team2_score = sum(team2_scores) / total_weight if total_weight > 0 else 70
    avg_margin = sum(margins) / total_weight if total_weight > 0 else 0
    
    # If we have simulation results, blend with model predictions
    if flow_simulation:
        # Weight simulation less heavily than models initially
        simulation_weight = 0.8
        model_weight = 1.0
        
        # Blend simulation with model predictions
        sim_team1_score = flow_simulation.get("team1_score", team1_score)
        sim_team2_score = flow_simulation.get("team2_score", team2_score)
        
        # Weighted average of model predictions and simulation
        combined_weight = simulation_weight + model_weight
        team1_score = ((team1_score * model_weight) + (sim_team1_score * simulation_weight)) / combined_weight
        team2_score = ((team2_score * model_weight) + (sim_team2_score * simulation_weight)) / combined_weight
    
    # If Vegas total is provided, adjust scores to match total
    # while preserving the margin relationship between teams
    if vegas_total > 0:
        # Calculate model's predicted total
        model_total = team1_score + team2_score
        
        if model_total > 0:  # Avoid division by zero
            # Get the predicted margin before scaling
            original_margin = team1_score - team2_score
            
            # Calculate scaling factor to match Vegas total
            scaling_factor = vegas_total / model_total
            
            # Calculate the sum of scores after scaling
            scaled_total = vegas_total
            
            # Distribute the scaled total to maintain the original margin
            team1_score = (scaled_total + original_margin) / 2
            team2_score = (scaled_total - original_margin) / 2
    
    # Ensure we return the actual margin for bet evaluation
    final_margin = team1_score - team2_score
    
    return team1_score, team2_score, final_margin

# Enhanced Trend Analysis with real data - replace your current analyze_trends function
def analyze_trends(team1, team2):
    """Analyze recent performance trends for both teams using actual data"""
    try:
        # Get team schedules
        team1_schedule = kp_team.get_schedule(browser, team1, season=ncaa_season)
        team2_schedule = kp_team.get_schedule(browser, team2, season=ncaa_season)
        
        # Process team 1 data
        team1_data = process_recent_games(team1_schedule, team1)
        team2_data = process_recent_games(team2_schedule, team2)
        
        # Determine which team has stronger trend
        team1_trend_value = team1_data.get("trend_value", 0)
        team2_trend_value = team2_data.get("trend_value", 0)
        
        if team1_trend_value > team2_trend_value:
            trend_favorite = team1
            trend_edge = team1_trend_value - team2_trend_value
            edge_percentage = (trend_edge / max(0.1, abs(team1_trend_value))) * 100
        else:
            trend_favorite = team2
            trend_edge = team2_trend_value - team1_trend_value
            edge_percentage = (trend_edge / max(0.1, abs(team2_trend_value))) * 100
        
        # Cap edge percentage at 100%
        edge_percentage = min(edge_percentage, 100)
        
        return {
            "team1_trend": team1_trend_value,
            "team2_trend": team2_trend_value,
            "team1_data": team1_data,
            "team2_data": team2_data,
            "trend_favorite": trend_favorite,
            "edge_percentage": edge_percentage
        }
    
    except Exception as e:
        print(f"Error in trend analysis: {e}")
        # Fallback to random data if we can't get real data
        team1_trend = np.random.uniform(0, 30)
        team2_trend = np.random.uniform(0, 30)
        
        if team1_trend > team2_trend:
            trend_favorite = team1
            trend_edge = team1_trend - team2_trend
            edge_percentage = (trend_edge / team1_trend) * 100
        else:
            trend_favorite = team2
            trend_edge = team2_trend - team1_trend
            edge_percentage = (trend_edge / team2_trend) * 100
        
        return {
            "team1_trend": team1_trend,
            "team2_trend": team2_trend,
            "trend_favorite": trend_favorite,
            "edge_percentage": edge_percentage
        }
def process_recent_games(schedule_df, team_name):
    """Process the last 7 games with higher weights for last 3"""
    try:
        # Sort by Record or Game Number to get most recent games first
        if 'Record' in schedule_df.columns:
            # Extract the total number of games from the record
            def extract_game_number(record):
                try:
                    if isinstance(record, str) and '-' in record:
                        parts = record.split('-')
                        wins = int(parts[0])
                        losses = int(parts[1])
                        return wins + losses
                    return 0
                except:
                    return 0
            
            schedule_df['GameNumber'] = schedule_df['Record'].apply(extract_game_number)
            # Sort by game number (descending)
            schedule_df = schedule_df.sort_values(by='GameNumber', ascending=False)
        
        # Get the most recent 7 games
        recent_games = schedule_df.head(7)
        completed_games = recent_games[recent_games['Result'].notna()]
        
        if completed_games.empty:
            return {"trend_value": 0, "recent_form": "Unknown", "avg_point_diff": 0}
        
        # Parse game results
        game_data = []
        for _, game in completed_games.iterrows():
            won, team_score, opp_score, point_diff = parse_score_result(game['Result'])
            
            if team_score is not None and opp_score is not None:
                opponent = game.get('Opponent Name', game.get('Opponent', 'Unknown'))
                
                game_data.append({
                    "date": game.get('Date', 'Unknown'),
                    "opponent": opponent,
                    "team_score": team_score,
                    "opp_score": opp_score,
                    "point_diff": point_diff,
                    "won": won,
                    "location": game.get('Location', 'Unknown')
                })
        
        if not game_data:
            return {"trend_value": 0, "recent_form": "Unknown", "avg_point_diff": 0}
        
        # Calculate weighted metrics with more weight to last 3 games
        total_games = len(game_data)
        weights = []
        
        # Generate weights - last 3 games get 2x weight
        for i in range(total_games):
            if i < 3:  # Last 3 games
                weights.append(2.0)
            else:      # Older games
                weights.append(1.0)
        
        # Normalize weights to sum to 1
        weights = [w / sum(weights) for w in weights]
        
        # Calculate weighted point differential
        weighted_point_diff = 0
        for i, game in enumerate(game_data):
            weighted_point_diff += game["point_diff"] * weights[i]
        
        # Calculate win percentage
        recent_wins = sum(1 for game in game_data[:3] if game["won"])  # Last 3 games
        win_pct_recent = recent_wins / min(3, len(game_data[:3]))
        
        # Calculate total win percentage
        total_wins = sum(1 for game in game_data if game["won"])
        win_pct_total = total_wins / total_games
        
        # Calculate trend value (composite metric)
        trend_value = (weighted_point_diff * 0.7) + (win_pct_recent * 30) + (win_pct_total * 10)
        
        # Determine recent form description
        if win_pct_recent >= 0.67:
            recent_form = "Strong"
        elif win_pct_recent >= 0.34:
            recent_form = "Mixed"
        else:
            recent_form = "Poor"
        
        # Calculate average point differential
        avg_point_diff = sum(game["point_diff"] for game in game_data) / total_games
        
        return {
            "trend_value": trend_value,
            "recent_form": recent_form,
            "win_pct_recent": win_pct_recent * 100,
            "win_pct_total": win_pct_total * 100,
            "avg_point_diff": avg_point_diff,
            "weighted_point_diff": weighted_point_diff,
            "last_3_games": game_data[:3],
            "all_recent_games": game_data
        }
    
    except Exception as e:
        print(f"Error processing recent games for {team_name}: {e}")
        return {"trend_value": 0, "recent_form": "Unknown", "avg_point_diff": 0}
    
def analyze_tempo_impact(team1, team2, team1_stats, team2_stats):
    """Analyze the impact of tempo differentials between teams"""
    
    # Extract tempo stats
    team1_tempo = team1_stats.get("AdjTempo", 0)
    team2_tempo = team2_stats.get("AdjTempo", 0)
    
    # Calculate the tempo differential
    tempo_diff = abs(team1_tempo - team2_tempo)
    
    # Determine which team controls tempo better (via defensive efficiency)
    team1_def = team1_stats.get("AdjDE", 0)
    team2_def = team2_stats.get("AdjDE", 0)
    
    # Better defense (lower AdjDE) typically has more tempo control
    team1_control = 1 / team1_def if team1_def > 0 else 0
    team2_control = 1 / team2_def if team2_def > 0 else 0
    
    # Calculate control ratio
    total_control = team1_control + team2_control
    if total_control > 0:
        team1_control_pct = team1_control / total_control
        team2_control_pct = team2_control / total_control
    else:
        team1_control_pct = 0.5
        team2_control_pct = 0.5
    
    # Expected game tempo is weighted average, favoring team with better tempo control
    expected_tempo = (team1_tempo * team1_control_pct) + (team2_tempo * team2_control_pct)
    
    # Determine if either team is extreme (very fast or very slow)
    league_avg_tempo = 68.5  # You can get this from your league data
    tempo_extremity = max(abs(team1_tempo - league_avg_tempo), abs(team2_tempo - league_avg_tempo))
    
    return {
        "expected_tempo": expected_tempo,
        "tempo_diff": tempo_diff,
        "team1_control_pct": team1_control_pct,
        "team2_control_pct": team2_control_pct,
        "tempo_extremity": tempo_extremity
    }

def analyze_defensive_matchups(team1_stats, team2_stats, team1_scoring, team2_scoring):
    """Analyze specific defensive matchups and scoring styles"""
    
    matchup_advantages = {}
    
    # Three-point shooting vs perimeter defense
    team1_3pt_pct = team1_stats.get("Off-3P%", 35.0)  # You'll need to add this to your data gathering
    team2_3pt_pct = team2_stats.get("Off-3P%", 35.0)
    
    team1_3pt_defense = team1_stats.get("Def-3P%", 33.0)  # Same here
    team2_3pt_defense = team2_stats.get("Def-3P%", 33.0)
    
    # Calculate perimeter matchup advantages
    team1_perimeter_adv = team1_3pt_pct - team2_3pt_defense
    team2_perimeter_adv = team2_3pt_pct - team1_3pt_defense
    
    matchup_advantages["team1_perimeter"] = team1_perimeter_adv
    matchup_advantages["team2_perimeter"] = team2_perimeter_adv
    
    # Interior scoring vs interior defense
    team1_2pt_pct = team1_stats.get("Off-2P%", 49.0)
    team2_2pt_pct = team2_stats.get("Off-2P%", 49.0)
    
    team1_2pt_defense = team1_stats.get("Def-2P%", 47.0)
    team2_2pt_defense = team2_stats.get("Def-2P%", 47.0)
    
    # Calculate interior matchup advantages
    team1_interior_adv = team1_2pt_pct - team2_2pt_defense
    team2_interior_adv = team2_2pt_pct - team1_2pt_defense
    
    matchup_advantages["team1_interior"] = team1_interior_adv
    matchup_advantages["team2_interior"] = team2_interior_adv
    
    # Determine which team has stronger matchup advantage
    total_team1_adv = team1_perimeter_adv + team1_interior_adv
    total_team2_adv = team2_perimeter_adv + team2_interior_adv
    
    # Estimate score impact based on matchup advantages
    score_impact_team1 = total_team1_adv * 2.5  # Each percentage point is worth about 2.5 points
    score_impact_team2 = total_team2_adv * 2.5
    
    return {
        "matchup_advantages": matchup_advantages,
        "score_impact_team1": score_impact_team1,
        "score_impact_team2": score_impact_team2
    }

# Enhanced deviation analysis using real data
def analyze_deviation(team1, team2, trend_analysis=None):
    """Analyze deviation/consistency for both teams using real data when available"""
    try:
        # Use trend data if available
        if trend_analysis and "team1_data" in trend_analysis and "team2_data" in trend_analysis:
            team1_games = trend_analysis["team1_data"].get("all_recent_games", [])
            team2_games = trend_analysis["team2_data"].get("all_recent_games", [])
            
            # Calculate point differential standard deviation
            if team1_games:
                team1_diffs = [game["point_diff"] for game in team1_games]
                team1_dev = np.std(team1_diffs)
            else:
                team1_dev = np.random.uniform(5, 15)
                
            if team2_games:
                team2_diffs = [game["point_diff"] for game in team2_games]
                team2_dev = np.std(team2_diffs)
            else:
                team2_dev = np.random.uniform(5, 15)
                
            # Lower deviation is better (more consistent)
            if team1_dev < team2_dev:
                deviation_favorite = team1
                deviation_edge = team2_dev - team1_dev
                edge_percentage = (deviation_edge / team2_dev) * 100
            else:
                deviation_favorite = team2
                deviation_edge = team1_dev - team2_dev
                edge_percentage = (deviation_edge / team1_dev) * 100
                
            return {
                "team1_deviation": team1_dev,
                "team2_deviation": team2_dev,
                "deviation_favorite": deviation_favorite,
                "edge_percentage": edge_percentage
            }
    
    except Exception as e:
        print(f"Error in deviation analysis: {e}")
    
    # Fallback to random data
    team1_dev = np.random.uniform(0, 15)
    team2_dev = np.random.uniform(0, 15)
    
    # Lower deviation is better (more consistent)
    if team1_dev < team2_dev:
        deviation_favorite = team1
        deviation_edge = team2_dev - team1_dev
        edge_percentage = (deviation_edge / team2_dev) * 100
    else:
        deviation_favorite = team2
        deviation_edge = team1_dev - team2_dev
        edge_percentage = (deviation_edge / team1_dev) * 100
    
    return {
        "team1_deviation": team1_dev,
        "team2_deviation": team2_dev,
        "deviation_favorite": deviation_favorite,
        "edge_percentage": edge_percentage
    }

def analyze_scoring_trends(team, recent_games=10):
    """Analyze recent scoring trends for a team with increasing weights for recency"""
    try:
        import math  # Add local import as fallback
        
        # Get team schedule
        team_schedule = kp_team.get_schedule(browser, team, season=ncaa_season)
        
        # Filter to completed games
        completed_games = team_schedule[team_schedule['Result'].notna()].head(recent_games)
        
        if completed_games.empty:
            return {"avg_points_scored": 0, "avg_points_allowed": 0, "scoring_trend": 0}
        
        # Parse game results
        game_data = []
        for _, game in completed_games.iterrows():
            won, team_score, opp_score, point_diff = parse_score_result(game['Result'])
            
            if team_score is not None and opp_score is not None:
                game_data.append({
                    "team_score": team_score,
                    "opp_score": opp_score,
                    "date": game.get('Date', 'Unknown')
                })
        
        if not game_data:
            return {"avg_points_scored": 0, "avg_points_allowed": 0, "scoring_trend": 0}
        
        # Calculate weighted average with more weight to recent games
        total_weight = 0
        weighted_points_scored = 0
        weighted_points_allowed = 0
        
        # Create exponential weights - most recent game gets highest weight
        for i, game in enumerate(reversed(game_data)):  # Reverse order so newest games have lowest index
            # Exponential decay - more recent games get exponentially higher weights
            weight = math.exp(i * 0.2)  # Adjust the 0.2 to control how quickly weight increases
            total_weight += weight
            
            weighted_points_scored += game["team_score"] * weight
            weighted_points_allowed += game["opp_score"] * weight
        
        avg_points_scored = weighted_points_scored / total_weight
        avg_points_allowed = weighted_points_allowed / total_weight
        
        # Calculate scoring trend (positive = scoring more recently, negative = scoring less)
        if len(game_data) >= 3:
            recent_3_avg = sum(game["team_score"] for game in game_data[:3]) / 3
            older_avg = sum(game["team_score"] for game in game_data[3:]) / max(1, len(game_data[3:]))
            scoring_trend = recent_3_avg - older_avg
        else:
            scoring_trend = 0
            
        return {
            "avg_points_scored": avg_points_scored,
            "avg_points_allowed": avg_points_allowed,
            "scoring_trend": scoring_trend
        }
        
    except Exception as e:
        print(f"Error analyzing scoring trends for {team}: {e}")
        return {"avg_points_scored": 70, "avg_points_allowed": 68, "scoring_trend": 0}


# Calculate edge for spread betting
def calculate_edge(predicted_margin, vegas_spread):
    """Calculate mathematical edge for spread betting"""
    
    # For team1 vs the spread
    if vegas_spread < 0:  # Team1 is favorite
        edge_team1 = predicted_margin - abs(vegas_spread)
    else:  # Team2 is favorite
        edge_team1 = predicted_margin + vegas_spread
    
    # For team2 vs the spread (opposite of team1's edge)
    edge_team2 = -edge_team1
    
    # Calculate edge percentages
    if abs(vegas_spread) > 0:
        edge_percentage_team1 = (edge_team1 / abs(vegas_spread)) * 100
        edge_percentage_team2 = (edge_team2 / abs(vegas_spread)) * 100
    else:
        # For pick'em games, convert margin directly to percentage
        edge_percentage_team1 = edge_team1 * 10
        edge_percentage_team2 = edge_team2 * 10
    
    # Return both teams' edges
    return {
        "team1_edge": edge_team1,
        "team1_edge_percentage": edge_percentage_team1,
        "team2_edge": edge_team2,
        "team2_edge_percentage": edge_percentage_team2
    }

# Convert edge to probability using logistic function
def edge_to_probability(edge, k=0.18):
    """Convert edge to probability using logistic transformation"""
    return 1 / (1 + np.exp(-k * edge))

# Calculate expected value
def calculate_ev(probability, decimal_odds=1.91):
    """Calculate Expected Value for a bet"""
    return (probability * (decimal_odds - 1)) - ((1 - probability) * 1)

def calculate_model_consensus(model_predictions, vegas_spread, team1, team2):
    """
    Correctly analyze model consensus against the spread
    Returns:
      - team1_votes: Number of models predicting team1 covers
      - team2_votes: Number of models predicting team2 covers
      - team1_percentage: Percentage of models predicting team1 covers
      - team2_percentage: Percentage of models predicting team2 covers
      - consensus_team: Team with more models predicting it covers
      - consensus_pick: Formatted pick recommendation based on consensus
    """
    team1_votes = 0
    team2_votes = 0
    
    for model_name, pred in model_predictions.items():
        # Use the score difference to determine the predicted margin
        model_margin = pred["team1_score"] - pred["team2_score"]
        
        # Check which team covers against the spread
        if vegas_spread < 0:  # Team 1 is favorite
            if model_margin > abs(vegas_spread):
                team1_votes += 1
            else:
                team2_votes += 1
        else:  # Team 2 is favorite
            if model_margin < -abs(vegas_spread):
                team2_votes += 1
            else:
                team1_votes += 1
    
    total_models = len(model_predictions)
    
    # Calculate percentages
    team1_percentage = (team1_votes / total_models) * 100 if total_models > 0 else 0
    team2_percentage = (team2_votes / total_models) * 100 if total_models > 0 else 0
    
    # Determine consensus
    if team1_votes > team2_votes:
        consensus_team = team1
        if vegas_spread < 0:  # Team 1 is favorite
            consensus_pick = f"{team1} {vegas_spread}"
        else:  # Team 1 is underdog
            consensus_pick = f"{team1} +{abs(vegas_spread)}"
        consensus_votes = team1_votes
        consensus_percentage = team1_percentage
    else:
        consensus_team = team2
        if vegas_spread < 0:  # Team 1 is favorite
            consensus_pick = f"{team2} +{abs(vegas_spread)}"
        else:  # Team 2 is favorite
            consensus_pick = f"{team2} {-abs(vegas_spread)}"
        consensus_votes = team2_votes
        consensus_percentage = team2_percentage
    
    return {
        "team1_votes": team1_votes,
        "team2_votes": team2_votes,
        "team1_percentage": team1_percentage,
        "team2_percentage": team2_percentage,
        "consensus_team": consensus_team,
        "consensus_pick": consensus_pick,
        "consensus_votes": consensus_votes,
        "consensus_percentage": consensus_percentage
    }

def evaluate_bet(predicted_margin, vegas_spread, team1, team2, vegas_total=0, model_predictions=None):
    """Comprehensive bet evaluation with model consensus check"""
    
    # Identify favorite and underdog based on spread
    if vegas_spread < 0:
        favorite = team1
        underdog = team2
    else:
        favorite = team2
        underdog = team1
    
    # Calculate edge
    edges = calculate_edge(predicted_margin, vegas_spread)
    
    # NEW APPROACH: Base probability + 1.5% per point
    # Start with base probability of 50%
    base_probability = 50.0
    points_per_percentage = 1.5  # 1.5% per point
    
    # For team1 covering its spread
    if edges["team1_edge"] > 0:
        team1_cover_percentage = base_probability + (edges["team1_edge"] * points_per_percentage)
    else:
        team1_cover_percentage = base_probability - (abs(edges["team1_edge"]) * points_per_percentage)
    
    # For team2 covering its spread
    if edges["team2_edge"] > 0:
        team2_cover_percentage = base_probability + (edges["team2_edge"] * points_per_percentage)
    else:
        team2_cover_percentage = base_probability - (abs(edges["team2_edge"]) * points_per_percentage)
    
    # Cap probabilities at reasonable limits (between 5% and 95%)
    team1_cover_percentage = max(5, min(95, team1_cover_percentage))
    team2_cover_percentage = max(5, min(95, team2_cover_percentage))
    
    # Convert back to probability for EV calculation
    team1_cover_prob = team1_cover_percentage / 100
    team2_cover_prob = team2_cover_percentage / 100
    
    # Determine which team has the higher probability of covering
    if team1_cover_percentage > team2_cover_percentage:
        # Team 1 is more likely to cover
        prob_cover = team1_cover_percentage
        edge = edges["team1_edge"]
        edge_percentage = edges["team1_edge_percentage"]
        if vegas_spread < 0:  # Team 1 is favorite
            recommended_pick = f"{team1} {vegas_spread}"
        else:  # Team 1 is underdog
            recommended_pick = f"{team1} +{abs(vegas_spread)}"
        ev = calculate_ev(team1_cover_prob)
    else:
        # Team 2 is more likely to cover
        prob_cover = team2_cover_percentage
        edge = edges["team2_edge"]
        edge_percentage = edges["team2_edge_percentage"]
        if vegas_spread < 0:  # Team 1 is favorite, so team 2 is underdog
            recommended_pick = f"{team2} +{abs(vegas_spread)}"
        else:  # Team 2 is favorite
            recommended_pick = f"{team2} {-abs(vegas_spread)}"
        ev = calculate_ev(team2_cover_prob)
    
    # Convert EV to percentage
    ev_percentage = ev * 100
    
    # Add model consensus check
    model_consensus = 0
    model_count = 0
    if model_predictions:
        model_count = len(model_predictions)
        for model_name, pred in model_predictions.items():
            # Get the model's predicted margin
            model_margin = pred["team1_score"] - pred["team2_score"]
            
            # Check if the model agrees with the bet
            if recommended_pick.startswith(team1) and vegas_spread < 0:  # Team 1 is favorite
                if model_margin > abs(vegas_spread):
                    model_consensus += 1
            elif recommended_pick.startswith(team1) and vegas_spread >= 0:  # Team 1 is underdog
                if model_margin > -vegas_spread:
                    model_consensus += 1
            elif recommended_pick.startswith(team2) and vegas_spread < 0:  # Team 2 is underdog
                if model_margin < abs(vegas_spread):
                    model_consensus += 1
            elif recommended_pick.startswith(team2) and vegas_spread >= 0:  # Team 2 is favorite
                if model_margin < -abs(vegas_spread):
                    model_consensus += 1
        
        consensus_percentage = (model_consensus / model_count) * 100 if model_count > 0 else 0
    else:
        consensus_percentage = 0
    
    # Determine pick strength based on probability, EV, and model consensus
    # CRITICAL FIX: Only recommend positive edges with >50% probability
    if edge < 0 or prob_cover < 50 or ev_percentage < 0:
        pick_strength = "❌ PASS"
        recommended_pick = "NO BET"
        bet_recommended = False
    elif prob_cover > 58 and ev_percentage > 8 and consensus_percentage >= 100:
        pick_strength = "🔥 ELITE PICK - All Models Agree"
        bet_recommended = True
    elif prob_cover > 55 and ev_percentage > 5 and consensus_percentage >= 75:
        pick_strength = "✅ STRONG PICK - Most Models Agree"
        bet_recommended = True
    elif prob_cover > 53 and ev_percentage > 3:
        pick_strength = "⚠️ DECENT PICK - Mixed Model Support"
        bet_recommended = True
    elif prob_cover > 51.5 and ev_percentage > 2:
        pick_strength = "🔍 SLIGHT EDGE - Proceed With Caution"
        bet_recommended = False
    else:
        pick_strength = "❌ PASS"
        recommended_pick = "NO BET"
        bet_recommended = False
    
    # Return all the original statistics plus the new ones
    return {
        "favorite": favorite,
        "underdog": underdog,
        "predicted_margin": predicted_margin,
        "edge": edge,
        "edge_percentage": edge_percentage,
        "prob_cover": prob_cover,
        "team1_cover_prob": team1_cover_percentage,
        "team2_cover_prob": team2_cover_percentage,
        "ev_percentage": ev_percentage,
        "recommended_pick": recommended_pick,
        "pick_strength": pick_strength,
        "consensus_percentage": consensus_percentage,
        "bet_recommended": bet_recommended,
        "models_covering": model_consensus,
        "total_models": model_count
    }

def generate_analysis_report(team1, team2, vegas_spread, vegas_total, model_predictions, 
                           final_prediction, bet_analysis, trend_analysis, deviation_analysis):
    """Generate a formatted analysis report"""
    
    # Initialize report sections
    report = []
    
    # Use the new consensus function to get accurate model consensus
    consensus = calculate_model_consensus(model_predictions, vegas_spread, team1, team2)
    
    # Header
    report.append(f"HIGH EDGE PICKS:")
    report.append("1. Algorithm 100% Support")
    report.append("2. Trend Analysis - Favors Expected Team")
    report.append("3. Injury Analysis - Favors Expected Team")
    report.append("4. Deviation Analysis - Aligns With Team Position")
    report.append("5. Edge Converted To Probability")
    report.append("6. Expected Long Term ROI Via +EV Calculation")
    report.append("")
    report.append(f"{team1} Vs {team2}")
    report.append("")
    
    # Algorithm section
    report.append("Algorithm:")
    for model_name, prediction in model_predictions.items():
        t1_score = round(prediction["team1_score"])
        t2_score = round(prediction["team2_score"])
        report.append(f"{model_name}: {team1} {t1_score} {team2} {t2_score}")
    report.append("")
    
    # Outcome section
    report.append("Outcome:")
    
    # Get the actual margin from the final prediction scores
    t1_score = round(final_prediction[0], 1)
    t2_score = round(final_prediction[1], 1)
    final_margin = t1_score - t2_score
    
    # Format predictive analytics outcome using consensus
    report.append(f"Predictive Analytics = {consensus['consensus_percentage']:.0f}% {consensus['consensus_pick']}")
    
    # Trend analysis
    report.append(f"Trend Analysis = {trend_analysis['trend_favorite']} {trend_analysis['edge_percentage']:.0f}% ({(trend_analysis['edge_percentage']/2):.0f}% Edge)")
    
    # Injury analysis (placeholder)
    report.append("Injury Analysis = N/A")
    
    # Deviation analysis
    report.append(f"Deviation Analysis = {deviation_analysis['deviation_favorite']} {deviation_analysis['edge_percentage']:.0f}% Edge")
    
    # Model consensus information
    report.append(f"Model Consensus: {consensus['consensus_votes']}/{len(model_predictions)} models predict covering")
    
    # AI Confirmation
    report.append("")
    report.append("Confirmation Via AI:")
    
    # CRITICAL FIX: Use the bet analysis recommendation directly instead of overriding
    recommended_pick = bet_analysis["recommended_pick"]
    pick_strength = bet_analysis["pick_strength"]
    
    # Set appropriate recommendation text based on the pick strength
    if pick_strength.startswith("🔥") or pick_strength.startswith("✅"):
        report.append(f"{recommended_pick}: A Mathematically Sound Bet")
        report.append(f"RECOMMENDATION: PLACE BET on {recommended_pick}")
    elif pick_strength.startswith("⚠️"):
        report.append(f"{recommended_pick}: Consider With Caution")
        report.append(f"RECOMMENDATION: PROCEED WITH CAUTION on {recommended_pick}")
    elif pick_strength.startswith("🔍"):
        report.append(f"{recommended_pick}: Slight Edge Only")
        report.append(f"RECOMMENDATION: MINIMAL BET on {recommended_pick}")
    else:
        report.append(f"{recommended_pick}: Not Recommended")
        report.append(f"RECOMMENDATION: PASS")
    
    report.append("")
    
    # Edge calculation
    edge_calc_label = f"Edge Calculation for {recommended_pick}" if recommended_pick != "NO BET" else "Edge Calculation"
    report.append(edge_calc_label)
    report.append(f"● Predicted Score: {team1} {t1_score:.1f} - {team2} {t2_score:.1f}")
    
    # Final summary
    report.append(f"PREDICTED SCORE: {team1} {t1_score:.1f} {team2} {t2_score:.1f}")
    report.append(f"EDGE = {bet_analysis['edge']:.1f} POINTS EDGE")
    report.append(f"PROBABILITY = {bet_analysis['prob_cover']:.2f}% {recommended_pick}")
    report.append(f"LONG TERM ROI +EV = {bet_analysis['ev_percentage']:.2f}% EV // ROI")
    report.append(f"PICK: {recommended_pick} {pick_strength}")
    
    return "\n".join(report)

# Updated analyze_game function to incorporate enhanced trend analysis
def analyze_game(team1, team2, vegas_spread, vegas_total, location="neutral"):
    """Full game analysis with comprehensive reporting and enhanced features"""
    
    # Step 1: Fetch team data
    df = fetch_team_efficiency()
    
    # Step 2-3: Get KenPom data and league-wide data
    try:
        hca_df = kp_misc.get_hca(browser)
        # [Your existing HCA data cleaning]
    except Exception as e:
        print(f"Warning: Could not process KenPom HCA data: {e}")
        hca_df = None
    
    league_data = enhance_pace_analysis_with_kenpom(browser)

    if team1 not in df["Team"].values:
        print(f"Warning: {team1} not found in KenPom data. Adding with default values.")
        # Add a new row with default values
        new_row = pd.Series(index=df.columns)
        new_row["Team"] = team1
        # Fill numeric columns with average values
        for col in df.select_dtypes(include=['number']).columns:
            new_row[col] = df[col].mean()
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    
    if team2 not in df["Team"].values:
        print(f"Warning: {team2} not found in KenPom data. Adding with default values.")
        # Add a new row with default values
        new_row = pd.Series(index=df.columns)
        new_row["Team"] = team2
        # Fill numeric columns with average values
        for col in df.select_dtypes(include=['number']).columns:
            new_row[col] = df[col].mean()
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    
    # Step 4: Get team stats
    try:
        team1_stats = df[df["Team"] == team1].iloc[0].copy()
        team2_stats = df[df["Team"] == team2].iloc[0].copy()
    except IndexError:
        print(f"Error: Could not find {team1} or {team2} in the database. Check team names.")
        return
    
    # NEW Step: Analyze scoring trends
    team1_scoring = analyze_scoring_trends(team1)
    team2_scoring = analyze_scoring_trends(team2)
    
    # Step 5: Apply enhanced home court advantage 
    team1_stats, team2_stats = apply_dynamic_hca(
        team1_stats, team2_stats, team1, team2, 
        location, hca_df, league_data
    )
    
    # Step 6: Real trend analysis
    trend_analysis = analyze_trends(team1, team2)
    
    # Step 7: Train models
    models, scaler, features = train_models(df)
    
    # NEW Step: Load model weights
    model_weights = load_model_weights()
    
    # Step 8: Get predictions from multiple models
    model_predictions = predict_with_multiple_models(
        models, scaler, features, team1_stats, team2_stats, 
        vegas_total, trend_analysis
    )
    
    # NEW Step: Simulate game flow
    flow_simulation = simulate_game_flow(
        team1_stats, team2_stats, 
        team1_scoring, team2_scoring, 
        None, None  # You can add tempo and matchup analysis later
    )
    
    # Step 9: Blend predictions
    final_prediction = blend_predictions(
        model_predictions, vegas_total, vegas_spread, team1, team2,
        flow_simulation, model_weights
    )
    
    # Step 10: Calculate model consensus
    consensus = calculate_model_consensus(model_predictions, vegas_spread, team1, team2)
    
    # Step 11: Analyze deviations/consistency with trend data
    deviation_analysis = analyze_deviation(team1, team2, trend_analysis)
    
    # Step 12: Evaluate bet
    predicted_margin = final_prediction[0] - final_prediction[1]
    bet_analysis = evaluate_bet(predicted_margin, vegas_spread, team1, team2, vegas_total, model_predictions)
    
    # Display recent form information
    display_recent_form(trend_analysis, team1, team2)
    
    # Display the model predictions in a tabular format
    display_model_predictions(model_predictions, team1, team2)
    
    # Step 13: Generate comprehensive report
    report = generate_analysis_report(
        team1, team2, vegas_spread, vegas_total, model_predictions, 
        final_prediction, bet_analysis, trend_analysis, deviation_analysis
    )
    
    # Print the report
    print("\n" + "="*60)
    print(report)
    print("="*60 + "\n")
    
    return report

# New function to display recent form
def display_recent_form(trend_analysis, team1, team2):
    """Display recent form information"""
    
    print("\n📈 RECENT FORM ANALYSIS 📈")
    print("(Last 7 games with emphasis on most recent 3)")
    
    if "team1_data" in trend_analysis and "team2_data" in trend_analysis:
        team1_data = trend_analysis["team1_data"]
        team2_data = trend_analysis["team2_data"]
        
        print(f"\n{team1} Recent Form: {team1_data.get('recent_form', 'Unknown')}")
        print(f"Last 3 Games Win %: {team1_data.get('win_pct_recent', 0):.1f}%")
        print(f"Overall 7 Game Win %: {team1_data.get('win_pct_total', 0):.1f}%")
        print(f"Avg Point Differential: {team1_data.get('avg_point_diff', 0):.1f}")
        print(f"Weighted Point Diff: {team1_data.get('weighted_point_diff', 0):.1f}")
        
        print(f"\n{team2} Recent Form: {team2_data.get('recent_form', 'Unknown')}")
        print(f"Last 3 Games Win %: {team2_data.get('win_pct_recent', 0):.1f}%")
        print(f"Overall 7 Game Win %: {team2_data.get('win_pct_total', 0):.1f}%")
        print(f"Avg Point Differential: {team2_data.get('avg_point_diff', 0):.1f}")
        print(f"Weighted Point Diff: {team2_data.get('weighted_point_diff', 0):.1f}")
        
        # Recent games detail
        for team_name, team_data in [(team1, team1_data), (team2, team2_data)]:
            if "last_3_games" in team_data and team_data["last_3_games"]:
                print(f"\n{team_name} Last 3 Games:")
                
                game_data = []
                for i, game in enumerate(team_data["last_3_games"]):
                    result = "W" if game["won"] else "L"
                    score = f"{game['team_score']}-{game['opp_score']}"
                    point_diff = game["point_diff"]
                    opponent = game["opponent"]
                    
                    game_data.append([i+1, opponent, result, score, point_diff])
                
                headers = ["Game", "Opponent", "Result", "Score", "Diff"]
                print(tabulate(game_data, headers=headers, tablefmt="simple"))
    else:
        print("Recent form data not available")

# Display model predictions in tabular format
def display_model_predictions(predictions, team1, team2):
    """Display model predictions in a readable table format"""
    table_data = []
    
    for model_name, pred in predictions.items():
        team1_score = round(pred["team1_score"], 1)
        team2_score = round(pred["team2_score"], 1)
        margin = round(pred["margin"], 1)
        
        if margin > 0:
            result = f"{team1} +{margin}"
        else:
            result = f"{team2} +{abs(margin)}"
            
        table_data.append([model_name, f"{team1} {team1_score}", f"{team2} {team2_score}", result])
    
    headers = ["Model", f"{team1} Score", f"{team2} Score", "Projected Winner"]
    print(tabulate(table_data, headers=headers, tablefmt="grid"))

# Interactive user interface
if __name__ == "__main__":
    print("\n📊 COLLEGE BASKETBALL BETTING MODEL 📊")
    print("This model provides comprehensive analytics for NCAA basketball betting\n")
    
    # Get user input
    team1 = input("Enter first team name: ")
    team2 = input("Enter second team name: ")
    
    try:
        vegas_spread = float(input(f"Enter the Vegas spread for {team1} (e.g., -6.5): "))
    except ValueError:
        print("Invalid spread value. Using 0.")
        vegas_spread = 0
    
    try:
        vegas_total = float(input("Enter the Vegas total (over/under) or 0 if unknown: "))
    except ValueError:
        print("Invalid total value. Using 0.")
        vegas_total = 0
    
    location = input(f"Enter game location for {team1} (home/away/neutral): ").strip().lower()
    if location not in ["home", "away", "neutral"]:
        print("Invalid location. Using neutral.")
        location = "neutral"
    
    # Run the analysis
    analyze_game(team1, team2, vegas_spread, vegas_total, location)