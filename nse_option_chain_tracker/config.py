# Default watchlist: 5-10 liquid F&O stocks + optional indices
WATCHLIST = [
    "RELIANCE",
    "HDFCBANK",
    "ICICIBANK",
    "INFY",
    "TCS",
    "SBIN",
    "TATAMOTORS",
    "AXISBANK",
]

INDICES = ["NIFTY", "BANKNIFTY"]

# Number of strikes above and below ATM to track
STRIKES_AROUND_ATM = 5

# Polling interval in seconds (3-5 mins recommended for NSE)
POLL_INTERVAL_SECONDS = 180

# SQLite database path
DB_PATH = "option_chain_data.db"

# HTML Dashboard output path
DASHBOARD_PATH = "dashboard.html"
